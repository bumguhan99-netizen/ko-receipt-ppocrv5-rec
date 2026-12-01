"""End-to-End Korean Thermal Receipt OCR Inference Script.

Supports both:
  1. Bundled v2.0 weights in `./releases/v2/model` (default)
  2. Bundled v1.0 weights in `./model` (fallback, or pass `--rec-model-dir ./model`)
  3. Automatic download from Hugging Face Hub (`Beeam9/ko-receipt-ppocrv5-rec`, main = v2.0)

Usage:
    python predict.py receipt.jpg
    python predict.py receipt.jpg --device cpu --json-out result.json
    python predict.py receipt.jpg --det-model-dir ./PP-OCRv6_medium_det_infer
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from paddleocr import PaddleOCR

DEFAULT_REPO_ID = "Beeam9/ko-receipt-ppocrv5-rec"
REPO_ROOT = Path(__file__).resolve().parent
BUNDLED_MODEL_DIRS = (
    REPO_ROOT / "releases" / "v2" / "model",  # v2.0 (Hugging Face main)
    REPO_ROOT / "model",  # v1.0 (Hugging Face tag v1.0)
)


def resolve_recognizer_dir(rec_model_dir: str | None, repo_id: str) -> str:
    if rec_model_dir:
        return str(Path(rec_model_dir).resolve())
    for bundled in BUNDLED_MODEL_DIRS:
        if (bundled / "inference.pdiparams").is_file():
            return str(bundled)
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=repo_id)


def build_ocr(
    repo_id: str = DEFAULT_REPO_ID,
    rec_model_dir: str | None = None,
    det_model_name: str = "PP-OCRv5_mobile_det",
    det_model_dir: str | None = None,
    device: str = "gpu:0",
    limit_side_len: int = 1600,
    unclip_ratio: float = 1.479,
) -> PaddleOCR:
    resolved_rec_dir = resolve_recognizer_dir(rec_model_dir, repo_id)
    kwargs = dict(
        text_detection_model_name=det_model_name,
        text_recognition_model_name="korean_PP-OCRv5_mobile_rec",
        text_recognition_model_dir=resolved_rec_dir,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        text_det_limit_side_len=limit_side_len,
        text_det_unclip_ratio=unclip_ratio,
        device=device,
    )
    if det_model_dir:
        kwargs["text_detection_model_dir"] = str(Path(det_model_dir).resolve())
    return PaddleOCR(**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Korean Receipt OCR (PP-OCRv5 + ko-receipt-ppocrv5-rec)")
    parser.add_argument("image", help="Path to receipt image")
    parser.add_argument("--rec-model-dir", default=None, help="Local recognizer export dir (defaults to ./releases/v2/model, then ./model)")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face recognizer repo ID fallback")
    parser.add_argument("--det-model-name", default="PP-OCRv5_mobile_det", help="Detector model name")
    parser.add_argument("--det-model-dir", default=None, help="Optional local detector dir (e.g. PP-OCRv6_medium_det_infer)")
    parser.add_argument("--device", default="gpu:0", help="Inference device: gpu:0 or cpu")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save recognized lines as JSON")
    args = parser.parse_args()

    ocr = build_ocr(
        repo_id=args.repo_id,
        rec_model_dir=args.rec_model_dir,
        det_model_name=args.det_model_name,
        det_model_dir=args.det_model_dir,
        device=args.device,
    )
    results = ocr.predict(args.image)
    lines = []
    for res in results:
        texts = res.get("rec_texts", [])
        scores = res.get("rec_scores", [])
        for text, score in zip(texts, scores):
            print(f"[{score:.4f}] {text}")
            lines.append({"text": text, "score": round(float(score), 4)})

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps({"image": str(args.image), "lines": lines}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
