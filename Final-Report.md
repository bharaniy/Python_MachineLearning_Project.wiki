# Real VS Fake Job Posting Prediction
## Python and Deep Learning Project
### Team Members:
### 1. Mohit Sriram Tirumala Class ID:16292490
### 2. Bharani Yellanki Class ID:16293620

## Introduction:
Online Recruitment Fraud (ORF), to collect unsuspecting candidate’s personal information. The severity could escalate to extensive scams. The aim is to develop a classification model that uses NLP to predict if job postings are fake or real based on the job descriptions.

## Project Description:
Around 18,000 job descriptions are present out of which about 800 are fake. The data consists of both textual information and meta-information about the jobs. The dataset can be used to create classification models which can learn the job descriptions which are fraudulent.

## Dataset Description:
The dataset consists of fake_job_postings.csv file which has 18 columns out of which fraudulent column is the target column.
* job_id: Unique Job ID
* title: The title of the job ad entry.
* location: Geographical location of the job ad.
* department: Corporate department (e.g. sales).
* salary_range: Indicative salary range (e.g. 0,000-0,000)
* company_profile: A brief company description.
* description: The details description of the job ad.
* requirements: Enlisted requirements for the job opening.
* benefits: Enlisted offered benefits by the employer.
* telecommuting: True for telecommuting positions.
* has_company_logo: True if company logo is present.
* has_questions: True if screening questions are present.
* employment_type: Full-type, Part-time, Contract, etc.
* required_experience: Executive, Entry level, Intern, etc.
* required_education: Doctorate, Master’s Degree, Bachelor, etc.
* industry: Automotive, IT, Health care, Real estate, etc.
* function: Consulting, Engineering, Research, Sales etc.
* fraudulent: target column - Classification attribute.

## Approach: 
The objective is to use Natural Language Processing techniques and to create a model that gives us the most accuracy. The first step is data preprocessing using the NLTK package in Python. The null values are filled with mean values and the empty strings if it is a text column. We combine all the columns into one singe column called 'text' and perform lemmatizaion on it. After applying lemmatization, the data is split for test and train.
We have used TfIdf Vectorization method for word encoding. K Neighbors Classifiers have been used to create the model and predict. The accuracy achieved is 95%. Using a Deep learning model, we have got 99% accuracy.

## Text Preprocessing:
* The first preprocessing step we have done is to fill the null values in the dataset to empty string values. 
* lemmitization
* part of speech tagging
* remving puntuation stop words
* converting to lower
* vectorization

## Models:
1. KNN

2. SVM

3.Sequential

## SMOTE

### Printing the first few rows of the dataset:
![](https://github.com/bharaniy/Python_MachineLearning_Project/blob/master/Documentation/head.PNG)

### Details of the columns in the dataset:
![](https://github.com/bharaniy/Python_MachineLearning_Project/blob/master/Documentation/issum.PNG)

### After Lemmatization:
![](https://github.com/bharaniy/Python_MachineLearning_Project/blob/master/Documentation/lemm.PNG)

### Accuracy Score:
![](https://github.com/bharaniy/Python_MachineLearning_Project/blob/master/Documentation/score.PNG)

For the second increment, we have created two more models- a Support Vector Machines model and a Sequential Deep Learning model.
## Support Vector Machine Model:
In this model, we got the accuracy as 95.15%.
![](https://github.com/bharaniy/Python_MachineLearning_Project/blob/master/Documentation/svm.PNG)

## Sequential Model:
In this deep learning model, we have taken the input shape as the a 2D array where the number of input_dim is an array of size 104998. We have added 64 dense layers as the first input layer and decreased it to 32 for the next layer. Relu and sigmoid activation were used and the model was trained using the data from tdifd vectorization. 
We ran the model using 10 epochs and got the accuracy as 99%
![](https://github.com/bharaniy/Python_MachineLearning_Project/blob/master/Documentation/sequential.PNG)

### Tasks Remaining:
To create a DL model with text preprocessing. 

# Contribution:
Mohit Sriram Tirumala: Dataset identification, Preproccesing of Data,Creation of KNN model
Bharani Yellanki: Creation of SVM model, Sequential model


