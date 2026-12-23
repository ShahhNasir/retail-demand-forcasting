
# Dataset Setup

This project uses the M5 Forecasting Accuracy dataset from Kaggle.

Source:
https://www.kaggle.com/competitions/m5-forecasting-accuracy/data

## Required files

Place the downloaded files inside `data/raw/`:

- sales_train_validation.csv
- calendar.csv
- sell_prices.csv

## Data handling policy

- Raw datasets are kept unchanged.
- Processed datasets are generated through reproducible scripts.
- Dataset files are excluded from Git version control.
- Data validation is performed before model training.

## Expected directory structure

data/
└── raw/
    ├── sales_train_validation.csv
    ├── calendar.csv
    └── sell_prices.csv
