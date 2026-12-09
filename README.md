# Vir3D
## description
![Vir3D](figs/overview.png) 

## Getting Started
### dependencies
- Python 3.9.18
- Pytorch 1.13.1
- numpy 1.26.4
- pandas 2.2.3
- scanpy 1.9.1
- matplotlib 3.7.3
### How to run
If you want to manually setup Vir3D, we recommend you to use Anaconda to build the runtime environment. The ESMFold setup is based on the [official ESM repository](https://github.com/facebookresearch/esm).

#### Step 1: Clone this repository from Github.
```bash
git clone https://github.com/xingyili/Vir3D.git
cd Vir3D
```

#### Step 2: Predict protein structures using ESMFold.
```bash
export VIR3D_DATASET_DIR=data/raw/demo
python -m data.generate_features --config H3N2-cv.yaml
```

#### Step 3: Run Vir3D.
```bash
export VIR3D_DATASET_DIR=data/raw/demo
python main.py --config H3N2-cv.yaml
```

