# Lab 8 CNN Extension for Time Series Forecasting

## Project Overview

This project is part of a **review paper**, not a full experimental paper. Our final paper focuses on comparing **classical statistical forecasting methods** such as ARIMA, ETS, and Theta with **tree-based machine learning methods** such as Random Forest, XGBoost, and CatBoost for time series forecasting.

For this lab, we added a **small code-focused extension** using a **1D Convolutional Neural Network (1D CNN)** to better understand how CNN-based methods can be applied to time series data. This CNN implementation is included as an **exploratory programming exercise** that connects the literature review to practical model implementation. It is not the main focus of the paper, but it helps show how deep learning methods relate to the broader forecasting landscape.

## What This Submission Includes

This submission includes:

- `cnn_time_series.py` — Python code for a simple 1D CNN for univariate time series forecasting
- `README.md` — instructions for running the code and explanation of how it connects to the project
- optional short notes or write-up sections for the lab, if included in the folder

## Project Type

This is a **review-paper project**.

That means the goal of this lab is not to present a full original forecasting experiment. Instead, the goal is to:
- understand CNN concepts
- connect CNN-related methods to our forecasting topic
- demonstrate programming progress
- support the final review paper with a small implementation example

## Why a 1D CNN Was Used

A standard 2D CNN is designed for image tasks, so it would not match our paper well. Since our project is about **time series forecasting**, we used a **1D CNN**, which applies convolution across time steps instead of image pixels.

This makes the model more appropriate for sequential data and more relevant to the topic of forecasting.

## What the Code Does

The code implements a simple **1D CNN forecaster** for a univariate time series.

At a high level, the code:
1. creates or loads a time series
2. converts the series into sliding input windows
3. trains a 1D CNN to predict the next value from the previous values
4. evaluates the model using forecasting metrics such as:
   - MAE
   - RMSE
   - MAPE

The purpose of this code is to demonstrate how convolutional neural networks can be adapted for forecasting tasks.

## Requirements

I need Python 3 installed.

The code also requires these Python packages:
- torch
- numpy
- scikit-learn

## How to Run the Code

### 1. Open the project folder in VS Code or terminal

Make sure `cnn_time_series.py` is inside the folder.

### 2. Create a virtual environment

On Mac or Linux:

```bash
python3 -m venv .venv