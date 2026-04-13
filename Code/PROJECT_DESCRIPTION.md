# Descriptive Analysis for Predicting the Severity of Traffic Accidents in Spain

## 1. Introduction

This document describes in detail the development of a complete data science project, covering everything from exploratory analysis and data preparation to modeling using different machine learning algorithms and the interpretability of the best model obtained. The ultimate goal of the project is to build a predictive system capable of classifying the severity of traffic accidents based on multiple factors associated with their occurrence.

The work has been carried out entirely in a Jupyter Notebook environment, using the Python programming language along with its main libraries for efficient data manipulation (Pandas, NumPy), graphical visualization (Matplotlib, Seaborn), and the implementation of machine learning models (Scikit-learn, LightGBM, CatBoost, Random Forest, among others). Additionally, interpretability tools such as SHAP and LIME have been used to analyze the predictions of the final model.

The data used in this study have been obtained from official sources of the Spanish government, specifically through the open data portal [datos.gob.es](https://datos.gob.es), which provides access to statistical information on traffic accidents occurring on the Spanish road network. The original dataset contains detailed information on accidents that took place during the year 2024, including a total of 73 variables (both numerical and categorical) and 101,996 individual records.

The methodological process followed in this notebook comprises the following phases:
1. **Data loading and initial exploration**.
2. **Cleaning and treatment of missing values**, including the identification of special codes (998, 999).
3. **Selection of relevant variables** and creation of new features (feature engineering) to enhance predictive power.
4. **Univariate and multivariate descriptive statistical analysis**.
5. **Modeling** with various classification algorithms (logistic regression, decision trees, random forest, gradient boosting, etc.).
6. **Evaluation and comparison of models** using appropriate metrics (accuracy, precision, recall, F1-score, AUC-ROC).
7. **Interpretation of the best model** using explainability techniques to identify the most influential variables in predicting severity.

The result of this work is a predictive model that allows the classification of whether a traffic accident is severe (with fatalities or serious injuries within the first 24 hours), which can be very useful for authorities and road safety managers in decision-making and the implementation of preventive measures.

## 2. Objective

The main objective of this analysis is to build a classification model to predict whether a traffic accident is **severe** (with at least one fatality or serious injury within the first 24 hours) or not.

## 3. Methodology and Data Processing

### 3.1. Data Loading and Libraries

The necessary libraries for the analysis were imported, among others:
- **Pandas** and **NumPy** for data manipulation.
- **Matplotlib** and **Seaborn** for visualization.
- **Scikit-learn** for imputation of missing values.
- **Geopandas** (although not used in this phase).
- **LightGBM**, **CatBoost**, **SHAP**, **LIME**, among others, for the subsequent modeling phase.

The data was loaded from an Excel file (`BASE.xlsx`) into a pandas DataFrame.

### 3.2. Initial Exploration

An initial exploration was performed using `df.info()` and `df.describe()`. This allowed us to:
- Identify the number of records and variables.
- Detect the presence of possible missing values in several columns.
- Observe the existence of atypical values encoded as `998` (Not applicable) and `999` (Unspecified).

### 3.3. Selection of Relevant Variables

To reduce complexity and focus on the variables with the greatest explanatory power, a subset of 17 variables was selected, grouped into the following categories:

- **Temporal**: `MES`, `DIA_SEMANA`, `HORA`.
- **Location**: `COD_PROVINCIA`, `ZONA_AGRUPADA`.
- **Road characteristics**: `TIPO_VIA`, `TITULARIDAD_VIA`, `TRAZADO_PLANTA`.
- **Environmental conditions**: `CONDICION_METEO`, `CONDICION_ILUMINACION`, `CONDICION_FIRME`, `VISIB_RESTRINGIDA_POR`.
- **Traffic**: `CONDICION_NIVEL_CIRCULA`, `TOTAL_VEHICULOS`.
- **Accident type**: `TIPO_ACCIDENTE`.
- **Auxiliary target variables**: `TOTAL_MU24H` (fatalities) and `TOTAL_HG24H` (seriously injured), which were used to create the target variable.

### 3.4. Creation of New Variables (Feature Engineering)

Several derived variables were created to enrich the analysis:

- **`GRAVE` (Target)**: Binary variable indicating whether the accident is severe (`1`) or not (`0`). It is defined as `(TOTAL_MU24H + TOTAL_HG24H) > 0`. The original variables were immediately removed afterward to avoid data leakage.
- **`NIGHT`**: Indicates whether the accident occurred at night (from 0 to 6h or after 20h).
- **`WEEKEND`**: Indicates whether it occurred on a weekend (Saturday or Sunday).
- **`HIGH_TRAFFIC`**: Indicates whether the number of vehicles involved is greater than 2.
- **`HOLIDAY`**: Indicates whether the accident occurred in a month considered festive or with high mobility (January, April, August, December).

Finally, a label dictionary was created to facilitate the interpretation of categorical variables in the graphs.


## 4. Descriptive Analysis

### 4.1. Treatment of Missing Values

Different types of missing values were identified:
- **NaN**: Actual missing values.
- **998**: "Not applicable".
- **999**: "Unspecified".

It was decided to replace `998` and `999` with `NaN`. Then, the variable `TRAZADO_PLANTA` was removed because it had more than 60% missing values. For the remaining categorical variables with missing values, mode imputation (most frequent value) was applied using scikit-learn's `SimpleImputer`.

### 4.2. Distribución de Variables Numéricas

Se analizaron las distribuciones de `MES`, `DIA_SEMANA`, `HORA` y `TOTAL_VEHICULOS` mediante histogramas y boxplots. Esto permitió identificar la concentración de accidentes a lo largo del año, la semana y el día, así como la presencia de posibles valores atípicos.

### 4.3. Distribución de Variables Categóricas

Para cada variable categórica (incluyendo las creadas), se generaron gráficos de sectores (tipo tarta) y de barras que muestran la frecuencia relativa de cada categoría. Algunos hallazgos destacados incluyen:

- La mayoría de los accidentes ocurren en vías interurbanas (`ZONA_AGRUPADA`).
- La condición de firme más común es "seco y limpio" (`CONDICION_FIRME`).
- La mayoría de los accidentes ocurren con buena visibilidad (`VISIB_RESTRINGIDA_POR`).
- La variable `GRAVE` muestra un desbalance significativo entre clases (muchos más accidentes no graves), lo cual será relevante para la fase de modelado.

# 5. Modelling

## 5.1. Comparison of Baseline Models

To establish a reference point for evaluating more complex models, several baseline classifiers were trained and compared. These baselines represent the simplest possible strategies and help to understand the difficulty of the task, as well as the extent to which the features provide predictive information. The results are summarized in the table below:

| Model                     | Accuracy | Precision | Recall | F1-score |
|---------------------------|----------|-----------|--------|----------|
| Random classifier         | 0,82     | 0,10      | 0,10   | 0,10     |
| Dummy (most_frequent)     | 0,90     | 0,00      | 0,00   | 0,00     |
| Logistic Regression       | 0,90     | 0,78      | 0,02   | 0,03     |

- **Random classifier**: This model makes random predictions with equal probability for each class. It achieves an accuracy of 0,82, which is close to the proportion of the majority class (non-severe accidents). The precision, recall, and F1-score are all 0,10, indicating that random guessing does not identify the minority (severe) class effectively. This serves as a lower bound for meaningful performance.

- **Dummy (most_frequent)**: This model always predicts the majority class (non-severe). As a result, it achieves a high accuracy of 0,90, but completely fails to detect any severe accident (recall = 0,00, precision = 0,00, F1 = 0,00). This highlights the strong class imbalance in the dataset (target variable is not blanced) and shows that accuracy alone is a misleading metric for this problem.

- **Logistic Regression**: The logistic regression model also achieves 0,90 accuracy, the same as the majority-class dummy. However, its precision is high (0,78), meaning that when it predicts a severe accident, it is correct most of the time. Unfortunately, its recall is extremely low (0,02), indicating that it only captures 2% of the actual severe accidents. Consequently, the F1-score is very poor (0,03). This suggests that the model is overly conservative and struggles to identify the minority class, likely due to class imbalance.

**Conclusions from baseline comparison:**

All three baselines demonstrate that the classification task is challenging, especially for the minority (severe) class. The high accuracy of the majority-class dummy and logistic regression masks their inability to detect severe accidents. The random classifier confirms that random guessing is insufficient. These results justify the need for more advanced techniques, such as:

- Resampling methods (such as SMOTE) to address class imbalance.
- More powerful algorithms (such as Random Forest, CatBoosting) that can capture complex patterns.
- Careful metric selection (recall, F1-score, AUC-ROC) rather than accuracy to evaluate model performance.

## 5.2. Advanced models

In our dataset, the target variable `GRAVE` (severe accident) is highly imbalanced: only less than 10% of accidents are severe, while 90% are non‑severe. If we train a standard classifier without any adjustment, it will tend to predict the majority class (non‑severe) most of the time, achieving high accuracy but failing to detect severe accidents. This is unacceptable because missing a severe accident (false negative) can have serious consequences for road safety.

Therefore, we must apply **balancing techniques** to improve the model's sensitivity to the minority (severe) class. The strategies used in our models include:

- **Class weights**: Assign higher penalty to misclassifications of the minority class (such as Logistic Regression with `balanced` option).
- **SMOTE (Synthetic Minority Over‑sampling)**: Generates synthetic samples of the minority class to balance the training set.
- **Threshold adjustment**: Lowering the decision threshold (from the default 0,5 to 0,3–0,4) increases recall at the cost of more false positives.
- **Algorithm‑internal imbalance handling**: Some boosting algorithms (CatBoost, LightGBM) have built‑in parameters (`scale_pos_weight`, `auto_class_weights`) to account for imbalance.

The following table summarizes the results of the advanced models. Note that decimals are written with commas (European notation).

| Model                           | Recall | Precision | F1    | AUC   | TP    | FP     |
|---------------------------------|--------|-----------|-------|-------|-------|--------|
| CatBoost (th=0,5)               | 0,828  | 0,150     | 0,250 | 0,751 | 1.655 | 9.328  |
| Logistic Regression (balanced)  | 0,625  | 0,167     | 0,263 | 0,707 | 1.249 | 6.251  |
| LightGBM (high precision)       | 0,156  | 0,625     | 0,250 | 0,743 | 310   | 168    |
| Random Forest + SMOTE (th=0,4)  | 0,810  | 0,140     | 0,250 | 0,735 | 1.625 | 9.621  |
| Voting Ensemble (th=0,4)        | 0,910  | 0,130     | 0,230 | 0,751 | 1.817 | 11.831 |
| Ensemble RF+Cat (precision)     | 0,040  | 0,810     | 0,076 | 0,724 | 72    | 17     |
| Gaussian Naive Bayes (th=0,3)   | 0,316  | 0,189     | 0,236 | 0,674 | 631   | 2.714  |

#### CatBoost (threshold = 0,5)
- **Imbalance handling**: Uses internal `auto_class_weights` (inverse class frequency) and ordered boosting, which is robust to imbalance. No external resampling.
- **Advantages**: High recall (0,828) and good AUC (0,751). Very few false negatives (only 17% of severe accidents missed). Easy to use with default parameters.
- **Disadvantages**: Low precision (0,150) – many false positives. The default threshold may not be optimal for extreme imbalance.

#### Logistic Regression (balanced)
- **Imbalance handling**: Class weights inversely proportional to class frequencies (`class_weight='balanced'`). This penalizes severe‑accident errors more heavily.
- **Advantages**: Highest F1‑score (0,263) among all models, meaning the best balance between recall and precision. Simple and interpretable.
- **Disadvantages**: Recall (0,625) is lower than CatBoost and Voting Ensemble. Misses 37,5% of severe accidents. AUC (0,707) is moderate.

#### LightGBM (high precision)
- **Imbalance handling**: Optimised for precision by using a very high decision threshold (likely >0,8) and `scale_pos_weight`. This makes the model extremely conservative.
- **Advantages**: Very high precision (0,625) and very low false positives (only 168). Useful when false alarms are very costly.
- **Disadvantages**: Extremely low recall (0,156). Misses 84% of severe accidents. Not suitable for safety‑critical applications.

#### Random Forest + SMOTE (threshold = 0,4)
- **Imbalance handling**: SMOTE generates synthetic severe accidents in the training set, then a Random Forest is trained. The threshold is lowered to 0,4 to boost recall.
- **Advantages**: High recall (0,810), similar to CatBoost. AUC (0,735) is acceptable.
- **Disadvantages**: Low precision (0,140). Many false positives. Training with SMOTE can be computationally expensive and may introduce noise.

#### Voting Ensemble (threshold = 0,4)
- **Imbalance handling**: Combines predictions from several models (likely CatBoost, LightGBM, Random Forest) using soft voting, with a lowered threshold (0,4). The ensemble benefits from diverse error patterns.
- **Advantages**: **Highest recall (0,910)** – detects 91% of severe accidents. Also highest AUC (0,751) together with CatBoost.
- **Disadvantages**: Lowest precision (0,130) and highest number of false positives (11.831). The high false alarm rate may overwhelm operational resources.

#### Ensemble Random forest + CatBoosting (precision)
- **Imbalance handling**: Optimised for precision (likely using a very high voting threshold or majority vote). It sacrifices recall drastically.
- **Advantages**: Excellent precision (0,810) and extremely low false positives (17). Good for scenarios where only the most certain severe accidents should be flagged.
- **Disadvantages**: Very poor recall (0,040). Misses 96% of severe accidents. Not useful for primary detection.

#### Gaussian Naive Bayes (threshold = 0,3)
- **Imbalance handling**: Low decision threshold (0,3) to increase recall. No class weights or resampling.
- **Advantages**: Simple and fast.
- **Disadvantages**: Low recall (0,316), low precision (0,189), and lowest AUC (0,674). Outperformed by all ensemble methods.

#### CHOICE OF THE MODEL

The choice depends on the operational objective:

- **If the priority is to detect as many severe accidents as possible (maximise recall)** → **Voting Ensemble (th=0,4)** is the best, with 91% recall. This is ideal for early warning systems where missing a severe accident is unacceptable.
- **If we need a trade‑off between recall and precision (balanced performance)** → **CatBoost (th=0,5)** offers high recall (0,828) and the same AUC as the Voting Ensemble, with fewer false positives. It also has a higher F1 (0,250) than the Voting Ensemble.
- **If false positives are extremely costly (in cases of limited resources for intervention)** → **LightGBM (high precision)** or **Ensemble RF+Cat (precision)** could be considered, but their very low recall makes them unsuitable for primary detection. They could serve as a second‑stage filter.

Given the safety‑critical nature of the problem, recall should be prioritised. Therefore, the Voting Ensemble (th=0,4) is recommended as the best model, with CatBoost as a strong alternative that provides slightly better precision and similar AUC.

#### Comparison with Baselines

Recall that the best baseline model (Logistic Regression without balancing) achieved a recall of only 0,02. All advanced models dramatically improve recall (up to 0,91), confirming that advanced algorithms and imbalance handling techniques are essential for this task. The majority‑class dummy, despite its high accuracy (0,90), is useless because it never detects a severe accident.

#### Conclusions

- Class imbalance is severe and must be addressed using weights, resampling (SMOTE), or threshold tuning.
- **Voting Ensemble (th=0,4)** provides the highest recall (0,910) and is the best choice for detecting severe accidents.
- **CatBoost (th=0,5)** offers a good balance with high recall (0,828) and better precision.
- Precision‑optimised models (LightGBM high precision, Ensemble RF+Cat) are not suitable for primary detection due to extremely low recall.

## 5.3. Cross‑Validation of the Best Models (Based on Recall)

To evaluate the generalization ability of the best‑performing models and reduce the risk of overfitting, we applied 5 fold stratified cross‑validation (CV) to the models with the highest recall from the previous comparison. Cross‑validation is a good practice because it provides a more robust estimate of model performance by training and testing on different data splits, avoiding dependence on a single train‑test split. Stratification ensures that each fold maintains the same class distribution as the original dataset, which is critical given the strong imbalance.

The following table shows the mean recall and standard deviation across the 5 folds for each model.

| Model                          | Mean Recall (5 fold CV)  |
|--------------------------------|--------------------------|
| Voting Ensemble                | 0,7333 (±0,0144)         |
| Random Forest + SMOTE          | 0,6274 (±0,0120)         |
| CatBoost                       | 0,8119 (±0,0027)         |
| Logistic Regression (balanced) | 0,6415 (±0,0081)         |

- **CatBoost** achieves the highest mean recall (0,8119) with a very low standard deviation (0,0027), indicating excellent and stable performance across folds. It consistently captures more than 81% of severe accidents.
- **Voting Ensemble** shows a mean recall of 0,7333 (0,0144 sd). While still good, its performance is lower than in the initial evaluation (where it reached 0,910). This suggests that the initial result may have been optimistic due to a favourable train‑test split. Nevertheless, 0,733 is still a strong result.
- **Logistic Regression (balanced)** and **Random Forest + SMOTE** show mean recalls of 0,6415 and 0,6274, respectively, with moderate variance. They are outperformed by CatBoost and the Voting Ensemble.

Based on these cross‑validation results, CatBoost emerges as the most reliable and best‑performing model for detecting severe accidents, combining high recall with exceptional stability. The Voting Ensemble remains a viable alternative but with greater variability.

## 5.4. Cross‑Validation Results for the Best Model (CatBoost)

After selecting CatBoost as the best model based on recall and stability, we performed a 5‑fold stratified cross‑validation to obtain reliable estimates of all performance metrics. The results are summarised below:

| Metric     | Mean (± std)  |
|------------|---------------|
| Recall     | 0,8119 ± 0,0027 |
| Precision  | 0,1506 ± 0,0010 |
| F1         | 0,2541 ± 0,0015 |
| AUC        | 0,7486 ± 0,0037 |
| Accuracy   | 0,5326 ± 0,0031 |

- **Recall (0,812 ± 0,003)**: The model detects approximately 81% of all severe accidents. This is very high and confirms that CatBoost is excellent at identifying the minority class. The extremely low standard deviation (±0,003) indicates that this performance is consistent across all data folds.

- **Precision (0,151 ± 0,001)**: Only about 15% of the accidents predicted as severe are actually severe. This means the model produces many false positives. However, in the context of road safety, a low precision is often acceptable if the cost of missing a severe accident is very high. The standard deviation is negligible, showing stable behaviour.

- **F1‑score (0,254 ± 0,002)**: The harmonic mean of recall and precision is modest (0,25). This reflects the trade‑off: the model prioritises recall over precision. The low variance again indicates robustness.

- **AUC (0,749 ± 0,004)**: The Area Under the ROC Curve is 0,75, which is considered acceptable discriminative ability. It means that if we randomly pick one severe and one non‑severe accident, the model will assign a higher probability to the severe one about 75% of the time. The small standard deviation demonstrates that the ranking performance is stable.

- **Accuracy (0,533 ± 0,003)**: The overall accuracy is only 53%, which is slightly better than random guessing. This is expected because the dataset is highly imbalanced (≈90% non‑severe). Accuracy is not a meaningful metric for imbalanced classification, and we do not rely on it. The low standard deviation shows that the accuracy is also stable.

In summary, **CatBoost is a robust and effective model for identifying severe traffic accidents**, and its performance is stable across different subsets of the data. This makes it suitable for deployment in real‑world systems where detecting severe accidents is the primary goal.

## 5.5 Feature Importance Analysis

| Rank | Feature                                              | Importance |
|------|------------------------------------------------------|------------|
| 1    | `VISIB_RESTRINGIDA_POR_label_Other restrictions`     |    16,49   |
| 2    | `TITULARIDAD_VIA_label_Other`                        |    13,98   |
| 3    | `CONDICION_NIVEL_CIRCULA_label_Green level`          |    11,87   |
| 4    | `ZONA_AGRUPADA_label_Urban roads`                    |    6,33    |
| 5    | `TOTAL_VEHICULOS`                                    |    4,17    |
| 6    | `TIPO_ACCIDENTE_label_Rear-end collision`            |    4,02    |
| 7    | `TIPO_ACCIDENTE_label_Pedestrian hit`                |    2,87    |
| 8    | `TIPO_VIA_label_Single carriageway conventional road`|    2,66    |
| 9    | `TIPO_ACCIDENTE_label_Head-on collision`             |    2,54    |
| 10   | `TIPO_VIA_label_Other`                               |    2,39    |

The analysis of variable importance in the CatBoost model reveals which factors contribute most to predicting accident severity. The results show that restricted visibility due to various causes (category "Other restrictions" – i.e., a vision restriction different from vegetation, roadworks, other vehicles, etc., as observed in the dictionary of this variable, available in the "information of variables" section) is by far the most influential variable, with an importance of 16.5%. This has a clear explanation: any obstacle to the driver's vision, whether natural (vegetation, fog, sun glare) or artificial (buildings, road elements), drastically reduces reaction time and increases the likelihood of high‑impact collisions.

The second most important variable is road ownership in its "Other" category, which groups private roads, industrial access roads, or other roads not included in standard administrative types. These roads often have less strict maintenance, poorer signage, or irregular geometries, leading to more severe accident outcomes. The third variable is the traffic flow level "Green level", which indicates free‑flowing, uncongested traffic. Although at first glance this might seem a safe condition, it is actually associated with higher speeds; when an accident occurs under these circumstances, the kinetic energy involved is much greater, resulting in more severe consequences.

Urban roads appear in fourth place, reflecting a higher presence of vulnerable users (pedestrians, cyclists) and greater traffic complexity with multiple conflict points. Although speeds are typically lower, pedestrian strikes and side collisions can have very serious outcomes. The number of vehicles involved (fifth variable) is another expected factor: multi‑vehicle accidents accumulate greater energy and more opportunities for secondary impacts, increasing severity. Regarding accident type, rear‑end collisions, pedestrian hits, and head‑on collisions stand out, occupying the sixth, seventh, and ninth positions, respectively. High‑speed rear‑end collisions can be devastating; pedestrian strikes are a classic cause of fatalities; and head‑on collisions involve a relative speed equal to the sum of both vehicles' speeds, making them the most lethal. Finally, road type also provides relevant information: single carriageway conventional roads (without physical separation) and the "Other" category (i.e., more unusual roads) are environments with a higher risk of frontal and side collisions, as well as run‑off‑road accidents, which justifies their presence in the top 10.

Overall, the model has learned patterns that perfectly align with expert knowledge in road safety: visibility, speed (associated with free‑flowing traffic levels), the presence of vulnerable users in urban areas, the most aggressive collision types, and road characteristics are the key determinants of accident severity. This consistency with reality increases confidence in the model and makes it a valuable tool for prevention.

# 6. Interpretability

## 6.1 Partial dependence plot

The analysis of partial dependence plots (PDP) for the CatBoost model reveals us that all considered variables exhibit a positive or null relationship with the predicted probability of a severe accident, given that the observed value ranges extend from a minimum of zero to a strictly positive maximum. This implies that, within the set of analysed features, none show a clearly decreasing effect on severity. Instead, increasing the value of each variable (especially moving from 0 to 1 for binary categories) tends to raise the prediction of severity. For example, the PDP for road ownership “Other” indicates that accidents on private or unclassified roads sharply increase the predicted probability of severity, an effect similar to that observed for restricted visibility due to “Other restrictions” (strange visibility restrictions not mentionned by the authorities), where the presence of any visual obstacle triggers a marked rise in the model’s response. Likewise, the green traffic flow level, associated with free-flowing and high speeds, produces a pronounced increase in the probability of severity, while the continuous variable of the number of vehicles involved shows a sustained positive slope: the more vehicles, the higher the predicted severity. The PDPs for urban roads and for rear-end collision type also confirm that when these conditions are activated, the prediction shifts toward the severe outcome. Overall, the partial dependence plots demonstrate that the model has learned monotonic non-decreasing associations for these variables, where higher values (or the presence of the category) always add risk, with no protective effect observed within this subset of predictors. This directionality is consistent with road safety logic and reinforces the model’s validity for identifying critical severity situations.

## 6.2 Feature permutation importance

The evaluation of feature permutation importance using recall  as the reference metric reveals which variables most strongly affect the model’s ability to correctly identify severe accidents when they occur. The results show that rear-end collision type leads the ranking with a value of 0,0404 ± 0,0035, indicating that randomly shuffling the values of this variable reduces recall by more than 4%, making it the most critical factor for the model not to miss a severe accident. In second place, road ownership “Other” shows an importance of 0,0345 ± 0,0067, with a relatively high standard deviation suggesting some variability in the estimate, yet undoubtedly a very relevant role in predicting severity. The third position is occupied by side collision, with 0,0341 ± 0,0030, a value almost identical to the previous one, indicating that both side collisions and atypical road ownership are nearly equally decisive for not losing severe cases. Restricted visibility due to “Other restrictions” contributes 0,0272 ± 0,0039, closely followed by the green traffic flow level with 0,0197 ± 0,0015 and the total number of vehicles with 0,0191 ± 0,0011, the latter two having very small standard errors, which indicates that their importance is highly stable. Front-side collisions yield 0,0155 ± 0,0019, while dual carriageway only contributes 0,0069 ± 0,0009, head-on collision 0,0040 ± 0,0008, and free motorway 0,0037 ± 0,0010, these last three having a very reduced impact on recall. Overall, this permutation analysis demonstrates that the model fundamentally depends on a small group of predictors – accident type (rear-end and side), atypical road ownership, restricted visibility due to non‑specific obstacles, free‑flowing traffic (high speed), and number of vehicles – to maintain high sensitivity in detecting severe accidents. In contrast, features related to road type (motorway, dual carriageway) and head‑on collisions play a marginal role in the ability to recall positive cases.

## 6.3 H-Statistic

The computed H‑statistics for the most relevant predictors reveal generally low to moderate interaction levels, indicating that most features contribute to the prediction in a largely additive manner, though some exhibit non‑negligible synergistic effects. The highest interaction value corresponds to rear‑end collision type, with an H‑statistic of 0,1887, suggesting that approximately 19% of its total effect is involved in pairwise or higher‑order interactions with other variables, for instance with traffic flow level or number of vehicles, where the impact of a rear‑end collision on severity may be amplified under high‑speed or multi‑vehicle conditions. Restricted visibility due to other restrictions and side collision type show very similar interaction strengths, with H‑statistics of 0,1540 and 0,1538 respectively, indicating that these features also participate in moderate interactions, possibly with road ownership or urban location. Road ownership “Other” follows with 0,1304, while the green traffic flow level yields 0.1216, both reflecting mild interaction effects. In contrast, the total number of vehicles presents a markedly lower H‑statistic of 0,0704, implying that its contribution to severity prediction is predominantly additive and largely independent of other features, meaning that adding more vehicles increases severity risk in a straightforward manner without being substantially modulated by context. Overall, the H‑statistics confirm that while the model captures some interactions (especially involving accident type and visibility restrictions) the majority of predictive power comes from main effects. This moderate level of interaction is methodologically convenient because it enhances interpretability without sacrificing the model’s ability to learn complex patterns, and it aligns well with the permutation importance results where the same features dominate recall.

## 6.4 SHAP

Positive SHAP values indicate that the presence of that characteristic pushes the prediction toward the "severe" category, while negative values push it toward "non-severe". Colour intensity (High) indicates that the feature value is high.

**Factors that clearly increase severity (notable positive SHAP)**

The variables with the highest positive SHAP are those that, when present, cause the accident to be predicted as severe. First, road ownership "Other" (TITULARIDAD_VIA_label_Other) has a value of +0,8, making it the most influential factor in classifying an accident as severe. These are private roads, industrial access roads, or unclassified paths, where maintenance and design are often deficient. Second, restricted visibility due to "Other restrictions" (VISIB_RESTRINGIDA_POR_label_Other restrictions) contributes +0,7: any obstacle to vision (fog, vegetation, glare) reduces reaction time and dramatically increases the likelihood of severe consequences.

The third factor is green traffic flow level (CONDICION_NIVEL_CIRCULA_label_Green level), with +0,6. Although it may seem like a safe condition, it indicates free-flowing traffic and therefore high speeds; when an accident occurs in this context, the kinetic energy involved makes it severe. Accident types also carry significant weight: rear-end collisions add +0,5, pedestrian hits +0,3, side collisions +0,04, and head-on collisions +0,03. Urban roads (ZONA_AGRUPADA_label_Urban roads) contribute +0,4, reflecting the presence of vulnerable users and conflict points. Number of vehicles involved (+0,2) and weekend (+0,1) complete the group of factors that increase severity.

**Factors that reduce severity (negative SHAP)**

Although it may seem counterintuitive, some circumstances lead the model to classify the accident as non-severe. Free motorways (TIPO_VIA_label_Free motorway) have a SHAP of –0,01: physical separation of carriageways and the absence of intersections reduce severity, even at high speeds. Regional ownership (–0,02) also contributes to lower severity, possibly due to better maintenance. Heavy rain (CONDICION_ILUMINACION_label_Heavy rain) contributes –0,03: although it may increase the probability of an accident, drivers reduce their speed, and the resulting impacts are less severe. Terrain configuration (VISIB_RESTRINGIDA_POR_label_Terrain configuration) with –0,04 and unknown cause of reduced visibility (–0,05) are also associated with less severe accidents, probably because drivers adapt their speed on curves or because these records correspond to lower-severity situations.

The CatBoost model learns very clear patterns: atypical road ownership, poor visibility, free-flowing traffic (high speed), rear-end collisions or pedestrian hits, urban environments, and weekends are factors that sharply increase the probability of severity. In contrast, motorways, heavy rain, regional roads, and certain terrain configurations have a protective effect (they reduce severity). This directionality of SHAP values is fully consistent with road safety logic and validates the model's usefulness for identifying critical risk situations.