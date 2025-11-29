import logging
import pickle
from pathlib import Path
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


class CBIR_HIST:
    def __init__(self, index_path: Path = DATA_DIR / "hist_index.pkl", bins: int = 64):
        """Initialize CBIR system using color histograms

        Args:
            index_path (Path, optional): where to load/store index. Defaults to DATA_DIR/"hist_index.pkl".
            bins (int, optional): number of bins for histogram (uses 6-bit color space). Defaults to 64.
        """
        self.bins = bins
        self.bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        self.index: Dict[str, np.ndarray] = {}
        self.index_path = index_path

    def extract_features(self, image_path: Path) -> np.ndarray:
        """Extract color histogram from an image

        Args:
            image_path (Path): location of the image

        Raises:
            ValueError: invalid image provided

        Returns:
            np.ndarray: normalized histogram (64 bins for 6-bit color space)
        """
        # load image
        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(f"❌ Could not read image: {image_path}")

        # Convert to 6-bit color space (2 bits per channel)
        # Combines BGR channels into single value: BB GG RR (6 bits total = 64 bins)
        image = image.astype(np.uint8)
        arr_6bit = (
            ((image[..., 0] >> 6) << 4)  # Blue: 2 MSBs shifted to bits 4-5
            | ((image[..., 1] >> 6) << 2)  # Green: 2 MSBs shifted to bits 2-3
            | (image[..., 2] >> 6)  # Red: 2 MSBs in bits 0-1
        )

        # Compute histogram and normalize
        hist, _ = np.histogram(arr_6bit.flatten(), bins=self.bins, range=(0, self.bins))
        hist = hist.astype(np.float32)
        hist = hist / hist.sum()  # Normalize to sum to 1

        return hist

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
                    histogram = self.extract_features(img_path)
                    if histogram is not None:
                        self.index[str(img_path)] = histogram
                        logger.debug(f"✅ Indexed {img_path}")
                    else:
                        logger.warning(f"⚠️ No histogram found for {img_path}")
                except Exception as e:
                    logger.error(f"❌ Error processing {img_path}: {e}")

        logger.info(f"✅ Indexed {len(self.index)} images")

    def compute_similarity(self, hist1: np.ndarray, hist2: np.ndarray) -> float:
        """Compute similarity between two histograms using L2 norm

        Args:
            hist1 (np.ndarray): normalized histogram 1
            hist2 (np.ndarray): normalized histogram 2

        Returns:
            float: similarity score (inverse of L2 distance, higher is more similar)
        """
        if hist1 is None or hist2 is None:
            return 0.0

        # Reshape histograms to (1, bins) for BFMatcher
        # BFMatcher expects descriptors as 2D arrays
        hist1_2d = hist1.reshape(1, -1).astype(np.float32)
        hist2_2d = hist2.reshape(1, -1).astype(np.float32)

        # Use BFMatcher to compute L2 distance
        matches = self.bf.match(hist1_2d, hist2_2d)

        # Get L2 distance from the match
        l2_distance = matches[0].distance

        # Convert distance to similarity score (inverse)
        # Add small epsilon to avoid division by zero
        similarity = 1.0 / (1.0 + l2_distance)

        return float(similarity)

    def search(
        self,
        query_image_path: Path,
        top_k: int = 5,
        show_progress: bool = True,
    ) -> List[Tuple[Path, float]]:
        """Search for similar images in the index using L2 norm histogram comparison

        Args:
            query_image_path (Path): path to the query image
            top_k (int, optional): number of top results to return. Defaults to 5.
            show_progress (bool, optional): show progress bar. Defaults to True.

        Returns:
            List[Tuple[Path, float]]: list of tuples containing image paths and similarity scores
        """
        if not self.index or len(self.index.keys()) == 0:
            logger.error(
                "❌ Index is empty. Please build or load the index before searching"
            )
            return []

        query_histogram = self.extract_features(query_image_path)

        if query_histogram is None:
            logger.error(f"❌ No histogram found for query image: {query_image_path}")
            return []

        # compute similarity scores for all indexed images
        similarities = []
        with logging_redirect_tqdm():
            for img_path_str, histogram in tqdm(
                self.index.items(), disable=not show_progress
            ):
                score = self.compute_similarity(query_histogram, histogram)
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
