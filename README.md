# ml_preprocess_lib

ml_preprocess_lib is a reusable Python library for automated machine learning preprocessing on messy tabular data. It loads CSV files into pandas DataFrames, handles missing values, scales numerical columns, encodes categorical columns, and runs full preprocessing workflows through a clean pipeline API.


-Folder Structure

ml_preprocess_lib/
├── ml_preprocess_lib/
│   ├── __init__.py
│   ├── data.py
│   ├── core.py
│   └── utils.py
├── tests/
│   ├── sample_data.csv
│   ├── test_core.py
│   └── test_data.py
├── README.md
├── pyproject.toml
└── requirements.txt


-Installation

From the project root:

In Terminal:
pip install -e .


Note: Install development requirements if needed:

In Terminal:
pip install -r requirements.txt

-Usage Example:

#import modules
from ml_preprocess_lib import (
    DataLoader,
    LabelEncoder,
    MeanImputer,
    ModeImputer,
    PreprocessingPipeline,
    StandardScaler,
)

# Load the CSV file you want to preprocess using load_csv() funtion that is included in the Dataloader class.

dataframe = DataLoader("tests/sample_data.csv").load_csv()

# create a preprocessing pipeline that stores the preprocessing steps and applies them to a CSV/DataFrame in order.

pipeline = PreprocessingPipeline()

# Add the preprocessing steps inside the class using the add_steps() method
#
pipeline.add_steps([
    MeanImputer(columns=["age", "income"]),
    ModeImputer(columns=["city", "purchased"]),
    StandardScaler(columns=["age", "income"]),
    LabelEncoder(columns=["city", "purchased"]),
])

# Apply the steps that you added using the run() method
cleaned = pipeline.run(dataframe)
print(cleaned)


Example CSV file:


age|income|city    |purchased|
25 |50000 |Istanbul|yes      |
   |60000 |Ankara  |no       |
35 |      |Istanbul|yes      |
40 |80000 |Izmir   |         |


Example output :


        age    income  city  purchased
0 -1.543033 -1.234427     1          1
1  0.000000 -0.308607     0          0
2  0.308607  0.000000     1          1
3  1.234427  1.543033     2          1



- Design Patterns Used:
1. Strategy Pattern
      - File: ml_preprocess_lib/core.py
      - Used in:
          - MeanImputer
          - MedianImputer
          - ModeImputer
          - StandardScaler
          - MinMaxScaler
          - LabelEncoder
          - OneHotEncoder
      - Each preprocessing algorithm has the same transform() interface, so the pipeline can use different strategies interchangeably.

2. Factory Pattern
      - File: ml_preprocess_lib/core.py
      - Used in:
          - StepFactory.create()
          - StepFactory.register()
      -It creates preprocessing step objects by name, such as "mean_imputer" or "standard_scaler".

3. Pipeline Architecture
      - File: ml_preprocess_lib/core.py
      - Used in:
          - PreprocessingPipeline
      -It stores multiple preprocessing steps and executes them in order on a DataFrame.



- 6 Learning Outcomes Checklist:
1.  Object-Oriented Programming (OOP):
	-The Project Uses classes, encapsulation, inheritance, and polymorphism to
    build the library's core components.For example:
     Classes: DataLoader, PreprocessingPipeline, MeanImputer, StandardScaler, etc. 
     Encapsulation: PreprocessingPipeline._steps  
     Inheritance:  MeanImputer, MedianImputer, and ModeImputer inherit from Imputer
     Polymorphism: PreprocessingPipeline.run() 
     Abstraction: PreprocessingStep abstract base class.

2. Functional Programming:
    -The project meets the Functional Programming criteria in ml_preprocess_lib/utils.py
    -It uses higher-order functions:
  def compose_functions(*functions):
    -compose_functions() accepts other functions as arguments and returns a new function called composed.
    -It also has:
  def apply_pipeline(dataframe, functions):
    -This applies a sequence of transformation functions to a DataFrame.

3.  Concurrency:
    -The project meets the concurrency criteria in ml_preprocess_lib/utils.py.
    -It uses ThreadPoolExecutor:
    -with ThreadPoolExecutor(max_workers=max_workers) as executor:
      return dict(executor.map(worker, columns))

    -This function is called process_columns_parallel().
    -It is used by preprocessing classes in ml_preprocess_lib/core.py, such as:
  - MeanImputer
  - MedianImputer
  - ModeImputer
  - StandardScaler
  - MinMaxScaler
  - LabelEncoder

4. Recursion:
    -The project meets the Recursion criteria in ml_preprocess_lib/utils.py.

    -The function is:
    def recursive_flatten_steps(steps):

    -It recursively flattens nested preprocessing step lists.
    -Example:
    [
        [MeanImputer(), ModeImputer()],
        StandardScaler()
    ]

    -becomes:
    [
        MeanImputer(),
        ModeImputer(),
        StandardScaler()
    ]

5. SOLID Principles
    -Single Responsibility Principle: Each class has one main job. DataLoader loads CSV files, imputers fill missing values, scalers scale numeric data, encoders encode categorical data, and  PreprocessingPipeline only coordinates steps.   
    -Open/Closed Principle: New preprocessing steps can be added by creating a new subclass of PreprocessingStep. The pipeline does not need to be changed. 
    -Liskov Substitution Principle: Any class that inherits from PreprocessingStep can be used inside PreprocessingPipeline, as long as it implements transform(). 
    -Interface Segregation Principle: Preprocessing classes only need to implement one simple method: transform(). They are not forced to implement unnecessary methods. 
    -Dependency Inversion Principle: PreprocessingPipeline depends on the abstract PreprocessingStep interface, not on concrete classes like MeanImputer or StandardScaler.                 

6. Architectural & Design Patterns:
    -A Pipline architecture and two Design patterns (Strategy Pattern, Factory Pattern) were used in this project:
    1. Strategy Pattern
      - File: ml_preprocess_lib/core.py
      - Used in:
          - MeanImputer
          - MedianImputer
          - ModeImputer
          - StandardScaler
          - MinMaxScaler
          - LabelEncoder
          - OneHotEncoder
      - Each preprocessing algorithm has the same transform() interface, so the pipeline can use different strategies interchangeably.

    2. Factory Pattern
        - File: ml_preprocess_lib/core.py
        - Used in:
            - StepFactory.create()
            - StepFactory.register()
        -It creates preprocessing step objects by name, such as "mean_imputer" or "standard_scaler".

    3. Pipeline Architecture
        - File: ml_preprocess_lib/core.py
        - Used in:
            - PreprocessingPipeline
        -It stores multiple preprocessing steps and executes them in order on a DataFrame.


The Installation and Usage Video Tutorial: 
 https://drive.google.com/file/d/1Fa1xpW79J1HWNY7sR_USsexVBKYwsJBi/view?usp=sharing
