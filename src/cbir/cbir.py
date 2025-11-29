import logging
import pickle
from pathlib import Path
import time
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


class CBIR_SIFT:
    def __init__(
        self, n_features: int = 500, index_path: Path = DATA_DIR / "sift_index.pkl"
    ):
        """Initialize CBIR system

        Args:
            n_features (int, optional): maximum number of features. Defaults to 500.
            index_path (Path, optional): where to load/store index. Defaults to DATA_DIR/"sift_index.pkl".
        """
        self.sift = cv2.SIFT.create(nfeatures=n_features)
        self.bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        self.index: Dict[str, np.ndarray] = {}
        self.index_path = index_path

    def extract_features(
        self, image_path: Path
    ) -> Tuple[Sequence[cv2.KeyPoint], np.ndarray]:
        """Extract the features from an image

        Args:
            image_path (Path): location of the image

        Raises:
            ValueError: ivalid image provided

        Returns:
            Tuple[Sequence[cv2.KeyPoint], np.ndarray]: keypoints and descriptors
        """
        # load image
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            raise ValueError(f"❌ Could not read image: {image_path}")

        # extract features
        return self.sift.detectAndCompute(image, None)  # type: ignore

    def build_index(self, image_dir: Path = DATA_DIR / "images") -> None:
        valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}

        # find all image files
        image_files = [
            f
            for f in image_dir.rglob("*")
            if f.is_file() and f.suffix.lower() in valid_extensions
        ]

        logger.info(f"✅ Found {len(image_files)} images in {image_dir}")

        # extract features and build index
        with logging_redirect_tqdm():
            for img_path in tqdm(image_files):
                try:
                    _, descriptors = self.extract_features(img_path)
                    if descriptors is not None:
                        self.index[str(img_path)] = descriptors
                        logger.debug(f"✅ Indexed {img_path}")
                    else:
                        logger.warning(f"⚠️ No descriptors found for {img_path}")
                except Exception as e:
                    logger.error(f"❌ Error processing {img_path}: {e}")

        logger.info(f"✅ Indexed {len(self.index)} images")

    def compute_similarity(
        self, desc1: np.ndarray, desc2: np.ndarray, ratio_threshold: float = 0.75
    ) -> float:
        """Compute similarity between two sets of descriptors

        Args:
            desc1 (np.ndarray): set of descriptors 1
            desc2 (np.ndarray): set of descriptors 2
            ratio_threshold (float, optional): ratio of threshold. Defaults to 0.75.

        Returns:
            float: similarity score (number of good matches)
        """
        if desc1 is None or desc2 is None:
            return 0.0

        # Use KNN matching with k = 2 (2 nearest neighbors)
        matches = self.bf.knnMatch(desc1, desc2, k=2)

        # Apply the ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair

                # if the ratio between the two nearest neighbors >= threshold, discard
                if m.distance < ratio_threshold * n.distance:
                    good_matches.append(m)

        return len(good_matches)

    def search(
        self,
        query_image_path: Path,
        top_k: int = 5,
        ratio_threshold: float = 0.75,
        show_progress: bool = True,
    ) -> List[Tuple[Path, float]]:
        """Search for similar images in the index

        Args:
            query_image_path (Path): path to the query image
            top_k (int, optional): number of top results to return. Defaults to 5.
            ratio_threshold (float, optional): ratio threshold for Lowe's ratio test. Defaults to 0.75.

        Returns:
            List[Tuple[Path, float]]: list of tuples containing image paths and similarity scores
        """
        if not self.index or len(self.index.keys()) == 0:
            logger.error(
                "❌ Index is empty. Please build or load the index before searching"
            )
            return []

        _, query_descriptors = self.extract_features(query_image_path)

        if query_descriptors is None:
            logger.error(f"❌ No descriptors found for query image: {query_image_path}")
            return []

        # compute similarity scores for all indexed images
        similarities = []
        with logging_redirect_tqdm():
            for img_path_str, descriptors in tqdm(
                self.index.items(), disable=not show_progress
            ):
                score = self.compute_similarity(
                    query_descriptors, descriptors, ratio_threshold
                )
                similarities.append((Path(img_path_str), score))

        # Sort by similarity score in descending order
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]

    def visualize_results(
        self,
        query_image_path: Path,
        results: List[Tuple[Path, float]],
        save_to_file: bool = False,
        output_path: Path = DATA_DIR / "results",
    ) -> np.ndarray | None:
        """Visualize the search results

        Args:
            query_image_path (Path): path to the query image
            results (List[Tuple[Path, float]]): list of tuples containing image paths and similarity scores
            output_path (Path, optional): directory to save the visualized results. Defaults to DATA_DIR / "results".
            save_to_file (bool, optional): whether to save the result to a file. Defaults to True.

        Returns:
            np.ndarray: the visualization grid image
        """
        query_image = cv2.imread(str(query_image_path))

        if query_image is None:
            logger.error(f"❌ Could not read query image: {query_image_path}")
            return

        # resize query image for better visualization
        h, w = 400, 400
        query_resized = cv2.resize(query_image, (w, h))

        cv2.putText(
            img=query_resized,
            text="Query",
            org=(10, 30),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=1,
            color=(255, 0, 155),
            thickness=2,
        )

        # Create query row (first row with just the query image)
        query_row_images = [query_resized]

        # Create result images
        result_images = []
        for img_path, score in results:
            result_image = cv2.imread(str(img_path))

            if result_image is None:
                logger.error(f"❌ Could not read result image: {img_path}")
                continue

            img_resized = cv2.resize(result_image, (w, h))

            cv2.putText(
                img=img_resized,
                text=f"Score: {score}",
                org=(10, 30),
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=1,
                color=(255, 0, 0),
                thickness=2,
            )
            result_images.append(img_resized)

        n_cols = 5

        # Pad query row with black images
        while len(query_row_images) < n_cols:
            query_row_images.append(np.zeros((h, w, 3), dtype=np.uint8))

        # Calculate rows needed for results
        n_result_rows = (
            (len(result_images) + n_cols - 1) // n_cols if result_images else 0
        )

        # Pad result images if necessary
        while len(result_images) < n_result_rows * n_cols:
            result_images.append(np.zeros((h, w, 3), dtype=np.uint8))

        # Build rows
        rows = []

        # Add query row
        query_row = np.hstack(query_row_images)
        rows.append(query_row)

        # Add result rows
        for i in range(n_result_rows):
            row = np.hstack(result_images[i * n_cols : (i + 1) * n_cols])
            rows.append(row)

        grid = np.vstack(rows)

        # Save the grid image if requested
        if save_to_file:
            # Ensure output directory exists
            output_path.mkdir(parents=True, exist_ok=True)

            # Save the grid image
            output_file = output_path / f"results_{query_image_path.stem}.jpg"
            cv2.imwrite(str(output_file), grid)
            logger.info(f"✅ Results saved to {output_file}")

        return cv2.cvtColor(grid, cv2.COLOR_BGR2RGB)

    def save_index(self) -> None:
        """Save index to path"""
        with open(self.index_path, "wb") as f:
            pickle.dump(self.index, f)
        logger.info(f"✅ Index saved to {self.index_path}")

    def load_index(self) -> None:
        """Load index from path"""
        if not self.index_path.exists():
            raise FileNotFoundError(f"❌ Index file not found: {self.index_path}")

        with open(self.index_path, "rb") as f:
            self.index = pickle.load(f)
        logger.info(f"✅ Index loaded from {self.index_path}")

    def calculate_metrics(self, num_queries: int = 50, top_k: int = 10) -> None:
        """Calculate and log basic metrics:

        Args:
            num_queries (int, optional): number of random queries to evaluate. Defaults to 50.

        Returns:
            - Average Retrival Time
            - Mean Average Precision (mAP)
            - Top 1 Accuracy
        """
        if not self.index or len(self.index.keys()) == 0:
            logger.error(
                "❌ Index is empty. Please build or load the index before calculating metrics"
            )
            return

        # choose 50 random images from the index as queries
        image_paths = list(self.index.keys())
        selected_queries = np.random.choice(
            image_paths, size=min(num_queries, len(image_paths)), replace=False
        )

        total_retrieval_time = 0.0
        total_average_precision = 0.0
        top_1_correct = 0
        # enumerate through queries
        with logging_redirect_tqdm():
            for path_str in tqdm(selected_queries):
                path = Path(path_str)
                # Extract class from filename (assumes format: class_*.ext)
                target_class = path.stem.split("_")[0]

                start_time = time.perf_counter()
                results = self.search(path, top_k=top_k, show_progress=False)
                end_time = time.perf_counter()

                retrieval_time = end_time - start_time
                total_retrieval_time += retrieval_time

                # Extract classes from results
                retrieved_classes = [res[0].stem.split("_")[0] for res in results]
                top_1_correct += int(retrieved_classes[0] == target_class)

                # Calculate precision: number of relevant results / total results
                average_precision = retrieved_classes.count(target_class) / top_k
                total_average_precision += average_precision

        avg_retrieval_time = total_retrieval_time / len(selected_queries)
        mean_average_precision = total_average_precision / len(selected_queries)
        top_1_accuracy = top_1_correct / len(selected_queries)

        logger.info(f"✅ Average Retrieval Time: {avg_retrieval_time:.4f} seconds")
        logger.info(f"✅ Mean Average Precision (mAP): {mean_average_precision:.4f}")
        logger.info(f"✅ Top-1 Accuracy: {top_1_accuracy:.4f}")
