# AI Assistance Log

This document lists our use of AI tools (ChatGPT, Gemini) in the project, as required. We verified all AI-generated content to ensure correctness.

### We mainly used AI in 3 areas: theoretical understanding,  code optimization, and visualizations/help with code clarity. Below is a concise summary and key examples illustrating the principles of use.

## 1. Theory & Concepts

| Topic | AI Contribution | Verification |
|-------|-----------------|-------------------------------------------|
| **DCT Math** | Explained the math behind Discrete Cosine Transform. | Checked the explanation against Wikipedia to make sure we understood it correctly. |
| **Feature Ideas** | Suggested spatial features and paper improvements. | We analyzed the logic. We only used features that made sense for our specific problem and discarded others (In fact, we rejected most of its ideas and used more of our own original ideas.). |

## 2. Code & Optimization

| Component | AI Contribution | Verification Method |
|-----------|-----------------|---------------------|
| **DCT Function** | Wrote a vectorized (fast) version of our iterative DCT function. | **Comparison:** We ran both the old (slow) and new (fast) functions. We verified the outputs were identical. |
| **XGBoost on GPU** | Helped adapt the code to run XGBoost on GPU. | Verified the code runs without errors and that accuracy is similar to the CPU version. |
| **Refactoring** | Shortened and cleaned up utility functions. | Checked the code logic manually and ran our tests to ensure the output didn't change. |

## 3. Visualization

| Task | AI Contribution           | Verification Method                                                                           |
|------|---------------------------|-----------------------------------------------------------------------------------------------|
| **Video Generation** | Wrote code to create our own visualizations "tripled" (Original, Input, Output vids side-by-side). | **Visual Check:** We watched the output videos to ensure the alignment and labels were correct. |
| **Graph Styling** | Provided code to improve graph colors and style. | Verified that the data values in the plots remained correct.                                  |
| **Code Clarity** | Improve code readability by adding comments and headings. | Logic & sanity check.                                                                         |
| **Project README** | Helped us draft the readme| manual inspection of every word                                                           |