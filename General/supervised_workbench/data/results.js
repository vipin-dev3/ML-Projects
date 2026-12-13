window.ML_LAB_RESULTS = {
  "linear_regression": {
    "slope": 6.2828,
    "intercept": 30.3991,
    "sample_prediction": {
      "hours": 6.5,
      "predicted_score": 71.24
    },
    "metrics": {
      "mae": 2.757,
      "mse": 8.813,
      "rmse": 2.969,
      "r2": 0.9545
    },
    "points": [
      {
        "hours": 1.0,
        "score": 33.94,
        "split": "test"
      },
      {
        "hours": 1.5,
        "score": 35.32,
        "split": "test"
      },
      {
        "hours": 2.0,
        "score": 41.67,
        "split": "train"
      },
      {
        "hours": 2.5,
        "score": 48.33,
        "split": "train"
      },
      {
        "hours": 3.0,
        "score": 45.78,
        "split": "train"
      },
      {
        "hours": 3.5,
        "score": 49.38,
        "split": "test"
      },
      {
        "hours": 4.0,
        "score": 59.33,
        "split": "train"
      },
      {
        "hours": 4.5,
        "score": 60.09,
        "split": "train"
      },
      {
        "hours": 5.0,
        "score": 59.36,
        "split": "test"
      },
      {
        "hours": 5.5,
        "score": 66.5,
        "split": "train"
      },
      {
        "hours": 6.0,
        "score": 66.58,
        "split": "train"
      },
      {
        "hours": 6.5,
        "score": 70.17,
        "split": "test"
      },
      {
        "hours": 7.0,
        "score": 76.25,
        "split": "train"
      },
      {
        "hours": 7.5,
        "score": 72.3,
        "split": "train"
      },
      {
        "hours": 8.0,
        "score": 76.56,
        "split": "train"
      },
      {
        "hours": 8.5,
        "score": 84.23,
        "split": "train"
      },
      {
        "hours": 9.0,
        "score": 86.26,
        "split": "train"
      },
      {
        "hours": 9.5,
        "score": 94.5,
        "split": "train"
      },
      {
        "hours": 10.0,
        "score": 93.82,
        "split": "train"
      }
    ],
    "chart": "assets/charts/01_linear_regression.png"
  },
  "logistic_regression": {
    "coef": 1.1705,
    "intercept": -3.8886,
    "decision_boundary_hours": 3.322,
    "accuracy": 0.8333,
    "confusion_matrix": [
      [
        3,
        1
      ],
      [
        0,
        2
      ]
    ],
    "sample_predictions": [
      {
        "hours": 2.0,
        "probability": 0.1754,
        "prediction": 0,
        "label": "FAILED"
      },
      {
        "hours": 3.7,
        "probability": 0.6088,
        "prediction": 1,
        "label": "PASSED"
      },
      {
        "hours": 6.0,
        "probability": 0.9583,
        "prediction": 1,
        "label": "PASSED"
      }
    ],
    "points": [
      {
        "hours": 0.5,
        "passed": 0
      },
      {
        "hours": 1.0,
        "passed": 0
      },
      {
        "hours": 1.5,
        "passed": 0
      },
      {
        "hours": 2.0,
        "passed": 0
      },
      {
        "hours": 2.2,
        "passed": 0
      },
      {
        "hours": 2.8,
        "passed": 0
      },
      {
        "hours": 3.0,
        "passed": 0
      },
      {
        "hours": 3.2,
        "passed": 1
      },
      {
        "hours": 3.5,
        "passed": 0
      },
      {
        "hours": 3.8,
        "passed": 1
      },
      {
        "hours": 4.0,
        "passed": 1
      },
      {
        "hours": 4.2,
        "passed": 0
      },
      {
        "hours": 4.5,
        "passed": 1
      },
      {
        "hours": 5.0,
        "passed": 1
      },
      {
        "hours": 5.5,
        "passed": 1
      },
      {
        "hours": 6.0,
        "passed": 1
      },
      {
        "hours": 6.5,
        "passed": 1
      },
      {
        "hours": 7.0,
        "passed": 1
      },
      {
        "hours": 8.0,
        "passed": 1
      },
      {
        "hours": 9.0,
        "passed": 1
      }
    ],
    "test_points": [
      {
        "hours": 0.5,
        "passed": 0
      },
      {
        "hours": 7.0,
        "passed": 1
      },
      {
        "hours": 6.0,
        "passed": 1
      },
      {
        "hours": 1.0,
        "passed": 0
      },
      {
        "hours": 3.5,
        "passed": 0
      },
      {
        "hours": 2.8,
        "passed": 0
      }
    ],
    "chart": "assets/charts/02_logistic_regression.png"
  },
  "knn": {
    "k": 5,
    "accuracy": 1.0,
    "scaler_mean": [
      132.7259,
      13.2765
    ],
    "scaler_scale": [
      17.1129,
      5.3045
    ],
    "mystery_fruit": {
      "weight": 145.0,
      "length": 8.5,
      "apple_votes": 5,
      "banana_votes": 0,
      "prediction": "Apple"
    },
    "points": [
      {
        "weight": 154.97,
        "length": 9.47,
        "label": 0,
        "name": "Apple",
        "split": "train"
      },
      {
        "weight": 148.62,
        "length": 7.77,
        "label": 0,
        "name": "Apple",
        "split": "train"
      },
      {
        "weight": 156.48,
        "length": 8.07,
        "label": 0,
        "name": "Apple",
        "split": "train"
      },
      {
        "weight": 165.23,
        "length": 6.58,
        "label": 0,
        "name": "Apple",
        "split": "train"
      },
      {
        "weight": 147.66,
        "length": 7.46,
        "label": 0,
        "name": "Apple",
        "split": "test"
      },
      {
        "weight": 147.66,
        "length": 8.11,
        "label": 0,
        "name": "Apple",
        "split": "train"
      },
      {
        "weight": 165.79,
        "length": 6.85,
        "label": 0,
        "name": "Apple",
        "split": "test"
      },
      {
        "weight": 157.67,
        "length": 8.38,
        "label": 0,
        "name": "Apple",
        "split": "train"
      },
      {
        "weight": 145.31,
        "length": 7.4,
        "label": 0,
        "name": "Apple",
        "split": "train"
      },
      {
        "weight": 155.43,
        "length": 7.71,
        "label": 0,
        "name": "Apple",
        "split": "train"
      },
      {
        "weight": 145.37,
        "length": 7.4,
        "label": 0,
        "name": "Apple",
        "split": "train"
      },
      {
        "weight": 145.34,
        "length": 9.85,
        "label": 0,
        "name": "Apple",
        "split": "train"
      },
      {
        "weight": 152.42,
        "length": 7.99,
        "label": 0,
        "name": "Apple",
        "split": "test"
      },
      {
        "weight": 130.87,
        "length": 6.94,
        "label": 0,
        "name": "Apple",
        "split": "train"
      },
      {
        "weight": 132.75,
        "length": 8.82,
        "label": 0,
        "name": "Apple",
        "split": "train"
      },
      {
        "weight": 144.38,
        "length": 6.78,
        "label": 0,
        "name": "Apple",
        "split": "test"
      },
      {
        "weight": 139.87,
        "length": 8.21,
        "label": 0,
        "name": "Apple",
        "split": "test"
      },
      {
        "weight": 153.14,
        "length": 6.04,
        "label": 0,
        "name": "Apple",
        "split": "train"
      },
      {
        "weight": 140.92,
        "length": 6.67,
        "label": 0,
        "name": "Apple",
        "split": "train"
      },
      {
        "weight": 135.88,
        "length": 8.2,
        "label": 0,
        "name": "Apple",
        "split": "test"
      },
      {
        "weight": 127.38,
        "length": 17.28,
        "label": 1,
        "name": "Banana",
        "split": "train"
      },
      {
        "weight": 121.71,
        "length": 17.72,
        "label": 1,
        "name": "Banana",
        "split": "train"
      },
      {
        "weight": 118.84,
        "length": 16.34,
        "label": 1,
        "name": "Banana",
        "split": "train"
      },
      {
        "weight": 116.99,
        "length": 16.21,
        "label": 1,
        "name": "Banana",
        "split": "train"
      },
      {
        "weight": 105.21,
        "length": 19.22,
        "label": 1,
        "name": "Banana",
        "split": "train"
      },
      {
        "weight": 112.8,
        "length": 20.03,
        "label": 1,
        "name": "Banana",
        "split": "train"
      },
      {
        "weight": 115.39,
        "length": 17.89,
        "label": 1,
        "name": "Banana",
        "split": "test"
      },
      {
        "weight": 130.57,
        "length": 19.51,
        "label": 1,
        "name": "Banana",
        "split": "test"
      },
      {
        "weight": 123.44,
        "length": 18.54,
        "label": 1,
        "name": "Banana",
        "split": "train"
      },
      {
        "weight": 102.37,
        "length": 17.03,
        "label": 1,
        "name": "Banana",
        "split": "train"
      },
      {
        "weight": 123.24,
        "length": 18.54,
        "label": 1,
        "name": "Banana",
        "split": "train"
      },
      {
        "weight": 116.15,
        "length": 20.31,
        "label": 1,
        "name": "Banana",
        "split": "train"
      },
      {
        "weight": 113.23,
        "length": 17.95,
        "label": 1,
        "name": "Banana",
        "split": "train"
      },
      {
        "weight": 126.12,
        "length": 20.35,
        "label": 1,
        "name": "Banana",
        "split": "train"
      },
      {
        "weight": 130.31,
        "length": 14.07,
        "label": 1,
        "name": "Banana",
        "split": "train"
      },
      {
        "weight": 129.31,
        "length": 19.23,
        "label": 1,
        "name": "Banana",
        "split": "train"
      },
      {
        "weight": 111.61,
        "length": 18.13,
        "label": 1,
        "name": "Banana",
        "split": "train"
      },
      {
        "weight": 116.91,
        "length": 17.55,
        "label": 1,
        "name": "Banana",
        "split": "test"
      },
      {
        "weight": 123.31,
        "length": 18.14,
        "label": 1,
        "name": "Banana",
        "split": "train"
      },
      {
        "weight": 129.76,
        "length": 15.02,
        "label": 1,
        "name": "Banana",
        "split": "test"
      }
    ],
    "chart": "assets/charts/03_knn_classification.png"
  },
  "decision_tree": {
    "classifier_accuracy": 0.8,
    "max_depth": 3,
    "applicants": [
      {
        "Credit_Score": 720,
        "Annual_Income_k": 60,
        "Existing_Debt": 0,
        "prediction": 1,
        "verdict": "APPROVED"
      },
      {
        "Credit_Score": 550,
        "Annual_Income_k": 30,
        "Existing_Debt": 1,
        "prediction": 0,
        "verdict": "REJECTED"
      }
    ],
    "rules_text": "|--- Credit_Score <= 667.50\n|   |--- class: 0\n|--- Credit_Score >  667.50\n|   |--- Annual_Income_k <= 43.50\n|   |   |--- Existing_Debt <= 0.50\n|   |   |   |--- class: 1\n|   |   |--- Existing_Debt >  0.50\n|   |   |   |--- class: 0\n|   |--- Annual_Income_k >  43.50\n|   |   |--- class: 1\n",
    "tree_nodes": [
      {
        "id": 0,
        "is_leaf": false,
        "feature": "Credit_Score",
        "threshold": 667.5,
        "left": 1,
        "right": 2,
        "gini": 0.5,
        "samples": 75,
        "counts": [
          0,
          0
        ],
        "predicted_class": 0
      },
      {
        "id": 1,
        "is_leaf": true,
        "feature": null,
        "threshold": null,
        "left": -1,
        "right": -1,
        "gini": 0.0,
        "samples": 35,
        "counts": [
          1,
          0
        ],
        "predicted_class": 0
      },
      {
        "id": 2,
        "is_leaf": false,
        "feature": "Annual_Income_k",
        "threshold": 43.5,
        "left": 3,
        "right": 6,
        "gini": 0.095,
        "samples": 40,
        "counts": [
          0,
          0
        ],
        "predicted_class": 0
      },
      {
        "id": 3,
        "is_leaf": false,
        "feature": "Existing_Debt",
        "threshold": 0.5,
        "left": 4,
        "right": 5,
        "gini": 0.408,
        "samples": 7,
        "counts": [
          0,
          0
        ],
        "predicted_class": 0
      },
      {
        "id": 4,
        "is_leaf": true,
        "feature": null,
        "threshold": null,
        "left": -1,
        "right": -1,
        "gini": 0.0,
        "samples": 5,
        "counts": [
          0,
          1
        ],
        "predicted_class": 1
      },
      {
        "id": 5,
        "is_leaf": true,
        "feature": null,
        "threshold": null,
        "left": -1,
        "right": -1,
        "gini": 0.0,
        "samples": 2,
        "counts": [
          1,
          0
        ],
        "predicted_class": 0
      },
      {
        "id": 6,
        "is_leaf": true,
        "feature": null,
        "threshold": null,
        "left": -1,
        "right": -1,
        "gini": 0.0,
        "samples": 33,
        "counts": [
          0,
          1
        ],
        "predicted_class": 1
      }
    ],
    "sample_rows": [
      {
        "Credit_Score": 602,
        "Annual_Income_k": 32,
        "Existing_Debt": 0,
        "Loan_Approved": 0
      },
      {
        "Credit_Score": 848,
        "Annual_Income_k": 59,
        "Existing_Debt": 0,
        "Loan_Approved": 1
      },
      {
        "Credit_Score": 770,
        "Annual_Income_k": 59,
        "Existing_Debt": 0,
        "Loan_Approved": 1
      },
      {
        "Credit_Score": 606,
        "Annual_Income_k": 57,
        "Existing_Debt": 1,
        "Loan_Approved": 0
      },
      {
        "Credit_Score": 571,
        "Annual_Income_k": 29,
        "Existing_Debt": 1,
        "Loan_Approved": 0
      },
      {
        "Credit_Score": 688,
        "Annual_Income_k": 65,
        "Existing_Debt": 0,
        "Loan_Approved": 1
      },
      {
        "Credit_Score": 520,
        "Annual_Income_k": 52,
        "Existing_Debt": 0,
        "Loan_Approved": 0
      },
      {
        "Credit_Score": 602,
        "Annual_Income_k": 31,
        "Existing_Debt": 0,
        "Loan_Approved": 0
      },
      {
        "Credit_Score": 621,
        "Annual_Income_k": 97,
        "Existing_Debt": 0,
        "Loan_Approved": 0
      },
      {
        "Credit_Score": 714,
        "Annual_Income_k": 96,
        "Existing_Debt": 0,
        "Loan_Approved": 1
      },
      {
        "Credit_Score": 830,
        "Annual_Income_k": 36,
        "Existing_Debt": 0,
        "Loan_Approved": 1
      },
      {
        "Credit_Score": 587,
        "Annual_Income_k": 58,
        "Existing_Debt": 0,
        "Loan_Approved": 0
      }
    ],
    "regressor": {
      "query_sqft": 1700,
      "predicted_price_usd": 306667.0,
      "dataset": [
        {
          "sqft": 800,
          "price_k": 180
        },
        {
          "sqft": 1000,
          "price_k": 210
        },
        {
          "sqft": 1200,
          "price_k": 240
        },
        {
          "sqft": 1400,
          "price_k": 270
        },
        {
          "sqft": 1600,
          "price_k": 310
        },
        {
          "sqft": 1800,
          "price_k": 340
        },
        {
          "sqft": 2000,
          "price_k": 390
        },
        {
          "sqft": 2200,
          "price_k": 420
        },
        {
          "sqft": 2500,
          "price_k": 480
        },
        {
          "sqft": 3000,
          "price_k": 560
        }
      ]
    },
    "chart": "assets/charts/04_decision_tree.png"
  },
  "random_forest": {
    "single_tree_accuracy": 0.8421,
    "random_forest_accuracy": 0.8947,
    "sample_patient": {
      "age": 58,
      "cholesterol": 260,
      "blood_pressure": 145,
      "bmi": 31.5,
      "low_risk_vote_pct": 34.6,
      "high_risk_vote_pct": 65.4,
      "verdict": "HIGH RISK"
    },
    "feature_importances": [
      {
        "feature": "Cholesterol",
        "score": 0.5437
      },
      {
        "feature": "Blood_Pressure",
        "score": 0.2181
      },
      {
        "feature": "BMI",
        "score": 0.1395
      },
      {
        "feature": "Age",
        "score": 0.0987
      }
    ],
    "sample_rows": [
      {
        "Age": 63,
        "Cholesterol": 273,
        "Blood_Pressure": 137,
        "BMI": 21.6,
        "Heart_Risk": 1
      },
      {
        "Age": 53,
        "Cholesterol": 212,
        "Blood_Pressure": 109,
        "BMI": 20.8,
        "Heart_Risk": 0
      },
      {
        "Age": 39,
        "Cholesterol": 245,
        "Blood_Pressure": 97,
        "BMI": 25.2,
        "Heart_Risk": 0
      },
      {
        "Age": 67,
        "Cholesterol": 201,
        "Blood_Pressure": 96,
        "BMI": 20.3,
        "Heart_Risk": 0
      },
      {
        "Age": 32,
        "Cholesterol": 245,
        "Blood_Pressure": 156,
        "BMI": 20.3,
        "Heart_Risk": 0
      },
      {
        "Age": 45,
        "Cholesterol": 281,
        "Blood_Pressure": 106,
        "BMI": 24.6,
        "Heart_Risk": 0
      },
      {
        "Age": 63,
        "Cholesterol": 300,
        "Blood_Pressure": 122,
        "BMI": 37.6,
        "Heart_Risk": 1
      },
      {
        "Age": 43,
        "Cholesterol": 292,
        "Blood_Pressure": 137,
        "BMI": 21.9,
        "Heart_Risk": 1
      },
      {
        "Age": 47,
        "Cholesterol": 178,
        "Blood_Pressure": 165,
        "BMI": 18.8,
        "Heart_Risk": 0
      },
      {
        "Age": 35,
        "Cholesterol": 185,
        "Blood_Pressure": 148,
        "BMI": 33.4,
        "Heart_Risk": 0
      },
      {
        "Age": 35,
        "Cholesterol": 162,
        "Blood_Pressure": 175,
        "BMI": 34.2,
        "Heart_Risk": 0
      },
      {
        "Age": 48,
        "Cholesterol": 309,
        "Blood_Pressure": 111,
        "BMI": 25.3,
        "Heart_Risk": 1
      }
    ],
    "car_regressor": {
      "query": {
        "age_years": 3,
        "mileage_k": 30,
        "horsepower": 160
      },
      "predicted_value_usd": 23140.0
    },
    "chart": "assets/charts/05_random_forest.png"
  }
};
