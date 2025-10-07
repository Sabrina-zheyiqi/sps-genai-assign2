# Assignment 2: CNN + CIFAR10 + API

## environment install
```bash
pip install -r requirements.txt

python train_cifar10.py

uvicorn infer_api:app --reload
