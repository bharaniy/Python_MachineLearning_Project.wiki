# Real VS Fake Job Posting Prediction
## Python and Deep Learning Project
### Team Members:
### 1. Mohit Sriram Tirumala Class ID:16292490
### 2. Bharani Yellanki Class ID:16293620

## Introduction:
The Recruitment/Hiring of employees is a critical process that which has been migrated to the cloud. Automated systems are used for the hiring process which happens through the online mode which is more accurate and cost-efficient. The online Mode Hiring process has some of the failure's and risk. It may leads to privacy loss of applicants which i known as Online Recruitment Fraud. The ORF tackling has not received any proper attention, which may lead to novel cyber security research topics.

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

## Data Visualizations:
![](https://github.com/bharaniy/Python_MachineLearning_Project/blob/master/Documentation/data_visualize.PNG)

![](https://github.com/bharaniy/Python_MachineLearning_Project/blob/master/Documentation/characters.PNG)


## Approach: 
The objective is to use Natural Language Processing techniques and to create a model that gives us the most accuracy. The first step is data preprocessing using the NLTK package in Python. The null values are filled with mean values and the empty strings if it is a text column. We combine all the columns into one singe column called 'text' and perform lemmatizaion on it. After applying lemmatization, the data is split for test and train.
We have used TfIdf Vectorization method for word encoding. K Neighbors Classifiers have been used to create the model and predict. The accuracy achieved is 95%. Using a Deep learning model, we have got 99% accuracy.

## Printing the first few rows of the dataset:
![](https://github.com/bharaniy/Python_MachineLearning_Project/blob/master/Documentation/head.PNG)

## Details of the columns in the dataset:
![](https://github.com/bharaniy/Python_MachineLearning_Project/blob/master/Documentation/issum.PNG)

## Text Preprocessing:
* The first preprocessing step we have done is to fill the null values in the dataset to empty string values. 

* Lemmatization:
The process of grouping together of different forms of a word so they can be analyzed as a single item. It is similar to stemming but also additionally provides more context to it.
 After Lemmatization:
![](https://github.com/bharaniy/Python_MachineLearning_Project/blob/master/Documentation/lemmitization.PNG)

![](https://github.com/bharaniy/Python_MachineLearning_Project/blob/master/Documentation/lemmitization_head)

* Part of speech tagging.

* Removing punctuation and stop words, to train the model better, these act as redundant values.
 
* Converting all the text to lower case.

*  Vectorization: 
    1. Count vectorizer - only counts the number of words in a document is not optimal when there are a lot of documents, and also gives count to unwanted words as well.
    2. tdifd vectorizer considers overall document weightage weights words by how often they appear in the document.
    3. F-IDF it balances out the term frequency (how often the word appears in the document) with its inverse document frequency (how often the term appears across all documents in the data set). This means that words like “a” and “the” will have very low scores as they’ll appear in all documents in your set.

![](https://github.com/bharaniy/Python_MachineLearning_Project/blob/master/Documentation/tfidf.PNG)

Code snippet for preprocessing:
![](https://github.com/bharaniy/Python_MachineLearning_Project/blob/master/Documentation/data_processing.PNG)

## Models:
## 1. KNN
K nearest Classifiers is one of the basic essential supervised classification algorithms in Machine Learning. In KNN, the distance between between new data point with every training example. Model picks K entries in the plotted data which are closest to the new data point. Then it does the majority vote i.e the most common class among those K entries will be the class of the new data point.
## Output:
![](https://github.com/bharaniy/Python_MachineLearning_Project/blob/master/Documentation/score.PNG)

## 2. SVM
It follows a technique that transforms data and based on the data and tranformations, it finds an optimal boundary between the possible outputs.

![](https://github.com/bharaniy/Python_MachineLearning_Project/blob/master/Documentation/svm.PNG)

## Output:
![](https://github.com/bharaniy/Python_MachineLearning_Project/blob/master/Documentation/svm.PNG)


## 3.Sequential
It is one of Keras API which uses TensorFLow. It is a Deep Learning model, where the model is trained based on the number of layers we specify. There are 3 main layers- Input layer, Hidden layer and the output layer. The input size is 104998. 
Input nodes are used to pass on the data to the hidden layers, hidden layers is the place where computations occurs. Output layer is used for activation function. 
The data is split into train and test data, model is compiled and trained using the fit function. 
Sigmoid activation has been used since we need to predict probability of the posting being fake or real.
We ran the model using 10 epochs and got the accuracy as 99%
![](https://github.com/bharaniy/Python_MachineLearning_Project/blob/master/Documentation/sequqntial.PNG)

![](https://github.com/bharaniy/Python_MachineLearning_Project/blob/master/Documentation/sequential.PNG)

This high accuracy is due to the imbalanced data. To over sample the data we have used SMOTE technique. 

## SMOTE
This is a statistical technique for increasing the number of cases in your dataset in a balanced way. The module works by generating new instances from existing minority cases that you supply as input. Since there are less number of fake postings, more fake postings cases are generated. 
We have trained the data after it had been over sampled. And we ran the same SVM model and received accuracy of 95.15% which is same as before. The output of SMOTE has been neutral in our dataset.
![](https://github.com/bharaniy/Python_MachineLearning_Project/blob/master/Documentation/smote.PNG)

![](https://github.com/bharaniy/Python_MachineLearning_Project/blob/master/Documentation/smote_after_svm.PNG)

### Increment 1: 
Identification of dataset, implementation of preprocessing techniques such as POS tagging. Creation of KNN model.

### Increment 2:
More preprocessing techniques were implemented- lemmitization. Creation of SVM and Sequential models.

### Final submission:
Analysis of Sequential model and implementation of SMOTE. 

###  Contribution:
Mohit Sriram Tirumala: Dataset identification, Creation of KNN model, SMOTE
Bharani Yellanki: Creation of SVM model, Sequential model, Preproccesing of Data


