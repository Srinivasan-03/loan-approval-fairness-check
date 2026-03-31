clc; clear; close all;
numSamples = 500;
Gender = categorical(randsample(["Male", "Female"], numSamples, true, [0.7, 0.3]))'; 
Age = randi([20, 60], numSamples, 1);
Income = randi([20000, 100000], numSamples, 1);
LoanApproved = randsample([0, 1], numSamples, true, [0.4, 0.6])'; 
GenderNum = double(Gender == "Male");
data = table(GenderNum, Age, Income, LoanApproved);
disp(head(data)) 
cv = cvpartition(height(data), 'HoldOut', 0.2);
trainData = data(training(cv), :);
testData = data(test(cv), :);
model = fitcensemble(trainData(:,1:3), trainData.LoanApproved, 'Method', 'Bag');
predictions = predict(model, testData(:,1:3));
accuracy = sum(predictions == testData.LoanApproved) / length(predictions);
fprintf('Model Accuracy: %.2f\n', accuracy);
importance = predictorImportance(model);
features = ["Gender", "Age", "Income"];
bar(importance)
set(gca, 'XTickLabel', features)
ylabel('Feature Importance')
title('Bias Detection: Feature Importance in Loan Approval')
figure;
scatter(data.GenderNum, data.LoanApproved, 'filled')
xlabel('Gender (Male=1, Female=0)')
ylabel('Loan Approval')
title('Bias Analysis: Gender Impact on Loan Approval')
grid on