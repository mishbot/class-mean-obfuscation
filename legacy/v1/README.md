# Legacy v1 pipeline

This is the original pipeline that trained the paper's fine-tuned model (v1,
`cs182-runs:/v1/merged`) and built its training splits. It is kept unchanged as
the record of how that model was produced; only its location moved.

Run everything from this folder. Instructions inside the files, such as
"Run from the project root" in `defense/train.py`, mean this folder: its own
`config`, `common` and `defense` modules must be imported instead of the
current top-level packages with the same names.

```bash
cd legacy/v1
pip install -r requirements.txt   # Python 3.11, in an environment of its own
modal run modal_app.py            # see the repository README for the other commands
python -m defense.train           # local training
```
