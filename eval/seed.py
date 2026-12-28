"""Index the documents of a folder for an evaluation run.

Usage: DOCUMENTS_COLLECTION=eval_documents MONGO_DB=secondbrain_eval python -m eval.seed eval/data/sample_corpus
Use the same two variables for eval.run_eval, so your own documents are neither searched nor changed.
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()


def main(folder: str) -> None:
    from secondbrain.queues.jobs import submit_file
    from secondbrain.rag.loaders.document_loader import SUPPORTED

    os.environ["UPLOAD_MODE"] = "inline"
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() in SUPPORTED:
            with open(path, "rb") as fh:
                r = submit_file(fh, path.name)
            print(f"{path.name}: {r['status']}, {r['chunks_indexed']} passages")


if __name__ == "__main__":
    main(sys.argv[1])
