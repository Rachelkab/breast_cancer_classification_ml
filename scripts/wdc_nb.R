# Load libraries
library(e1071)
library(caret)
library(ggplot2)
library(reshape2)
library(corrplot)
library(nnet)
library(dplyr)

# Load dataset
data <- read.csv(
  file.path("data", "wdbc.csv")
)
data$Class <- as.factor(data$Class)

# 1. Class Distribution
ggplot(data, aes(x = Class, fill = Class)) +
  geom_bar() +
  scale_fill_manual(values = c("#1f77b4", "#d62728")) +
  labs(title = "Class Distribution: Benign vs Malignant",
       x = "Class", y = "Count") +
  theme_minimal()

# 2. Boxplot for Radius
ggplot(data, aes(x = Class, y = Radius, fill = Class)) +
  geom_boxplot() +
  scale_fill_manual(values = c("#1f77b4", "#d62728")) +
  labs(title = "Boxplot of Radius by Class",
       x = "Class", y = "Radius") +
  theme_minimal()

# 3. Correlation Heatmap
num_data <- data[, sapply(data, is.numeric)]
corr_matrix <- cor(num_data)

corrplot(corr_matrix, method = "color",
         type = "lower", tl.cex = 0.7,
         title = "Correlation Heatmap")

# 4. Scatterplot: Radius vs Concavity
ggplot(data, aes(x = Radius, y = Concavity, color = Class)) +
  geom_point(alpha = 0.7) +
  scale_color_manual(values = c("#1f77b4", "#d62728")) +
  labs(title = "Scatterplot: Radius vs Concavity",
       x = "Radius", y = "Concavity") +
  theme_minimal()

# 5. Data Checks
colSums(is.na(data))
sum(duplicated(data))
summary(data)

# 6. Train-Test Split
set.seed(42)
train_idx <- createDataPartition(data$Class, p = 0.7, list = FALSE)
train <- data[train_idx, ]
test  <- data[-train_idx, ]

# 7. Naïve Bayes Model
nb_model <- naiveBayes(Class ~ ., data = train)
nb_pred <- predict(nb_model, test)
nb_conf_mat <- confusionMatrix(nb_pred, test$Class)
nb_conf_mat

# 8. Artificial Neural Network (ANN)
preproc <- preProcess(train[, -which(names(train) == "Class")],
                      method = c("center", "scale"))

train_scaled <- predict(preproc, train)
test_scaled  <- predict(preproc, test)

# Set seed for ANN reproducibility (ADDED)
set.seed(42)

ann_model <- nnet(Class ~ ., 
                  data = train_scaled, 
                  size = 3,
                  maxit = 500,
                  decay = 1e-3,
                  trace = FALSE)

ann_prob <- predict(ann_model, test_scaled, type = "raw")
ann_class <- ifelse(ann_prob > 0.5,
                    levels(data$Class)[2],
                    levels(data$Class)[1])

ann_class <- factor(ann_class, levels = levels(data$Class))
ann_conf_mat <- confusionMatrix(ann_class, test$Class)
ann_conf_mat

View(data)

# 9. Accuracy Comparison Plot 

# Extract accuracies
accuracy_nb <- nb_conf_mat$overall["Accuracy"]
accuracy_ann <- ann_conf_mat$overall["Accuracy"]

acc_df <- data.frame(
  Model    = c("ANN", "Naive Bayes"),
  Accuracy = c(as.numeric(accuracy_ann), as.numeric(accuracy_nb))
)

ggplot(acc_df, aes(x = Model, y = Accuracy, fill = Model)) +
  geom_col(width = 0.6) +
  ylim(0, 1) +
  labs(
    title = "Accuracy Comparison: Naive Bayes vs ANN",
    x = "Model",
    y = "Accuracy"
  ) +
  scale_fill_manual(values = c("ANN" = "#ff6f69", "Naive Bayes" = "#2ec4b6")) +
  theme_minimal()
