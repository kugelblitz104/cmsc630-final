import logging
import pickle
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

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
        self.bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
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
        for img_path in image_files:
            try:
                _, descriptors = self.extract_features(img_path)
                if descriptors is not None:
                    self.index[str(img_path)] = descriptors
                    logger.info(f"✅ Indexed {img_path}")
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
        self, query_image_path: Path, top_k: int = 5, ratio_threshold: float = 0.75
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
        for img_path_str, descriptors in self.index.items():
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
        output_path: Path = DATA_DIR / "results",
    ) -> None:
        """Visualize the search results

        Args:
            query_image_path (Path): path to the query image
            results (List[Tuple[Path, float]]): list of tuples containing image paths and similarity scores
            output_path (Path, optional): directory to save the visualized results. Defaults to DATA_DIR / "results".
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

        images = [query_resized]
        for img_path, score in results:
            result_image = cv2.imread(str(img_path))

            if result_image is None:
                logger.error(f"❌ Could not read result image: {img_path}")
                continue

            cv2.putText(
                img=result_image,
                text=f"Score: {score}",
                org=(10, 30),
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=1,
                color=(255, 0, 0),
                thickness=2,
            )
            images.append(result_image)

        n_cols = 5
        n_rows = 1 + (
            (len(images) + n_cols - 2) // n_cols
        )  # extra row for query, ceiling division

        # pad with black images if necessary
        while len(images) < n_rows * n_cols:
            images.append(np.zeros_like((h, w, 3), dtype=np.uint8))

        # make each row
        rows = []
        for i in range(n_rows):
            row = np.hstack(images[i * n_cols : (i + 1) * n_cols])
            rows.append(row)

        grid = np.vstack(rows)

        # Ensure output directory exists
        output_path.mkdir(parents=True, exist_ok=True)

        # Save the grid image
        output_file = output_path / f"results_{query_image_path.stem}.jpg"
        cv2.imwrite(str(output_file), grid)
        logger.info(f"✅ Results saved to {output_file}")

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
