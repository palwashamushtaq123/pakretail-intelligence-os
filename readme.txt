AI HACKATHON – RETAIL BUSINESS INTELLIGENCE SYSTEM
==================================================

Duration: 6 Hours
Team Size: 3–4 Students
Total Marks: 100

1. PROBLEM STATEMENT
--------------------

A retail company operating across Pakistan wants to develop
an intelligent system that can analyze sales data, classify
customer feedback, retrieve company policies and generate
actionable business recommendations using AI agents.

Your task is to develop an end-to-end AI-powered business
intelligence system using the provided dataset.

2. DATASET DESCRIPTION
-----------------------

A. orders.csv

Contains 5,015 sales records, including duplicate entries.

Columns:
- order_id: Unique order identifier
- order_date: Date of purchase
- city: Customer location
- product_id: Product identifier
- units: Quantity purchased
- discount_pct: Discount percentage
- channel: Online or Store
- status: Completed, Returned or Cancelled

B. products.csv

Contains information about 12 products.

Columns:
- product_id: Unique product identifier
- product_name: Name of the product
- category: Product category
- price_pkr: Original unit price in PKR

C. reviews.csv

Contains 1,200 unlabeled customer reviews.

Columns:
- review_id: Unique review identifier
- order_id: Associated order identifier
- review_text: Customer feedback

D. examples.csv

Contains labeled examples to help students understand
the classification categories.

These examples should not be included in the final
classification evaluation.

E. Knowledge_Base Folder

Contains six company documents.

- Return_Policy.txt
- Warranty_Policy.txt
- Delivery_Policy.txt
- Billing_Policy.txt
- Order_Fulfillment.txt
- Product_Catalog.txt

3. DATASET RELATIONSHIPS
-------------------------

orders.product_id = products.product_id
reviews.order_id = orders.order_id

4. TASK 1 – DATA ANALYSIS AND CLASSIFICATION (40 MARKS)
------------------------------------------------------

- Identify and handle duplicate records.
- Identify and handle missing values.
- Perform exploratory data analysis.
- Calculate total revenue after discounts.
- Identify the top five products by revenue.
- Analyze monthly sales trends.
- Compare city-wise sales performance.
- Compare online and store sales.
- Analyze cancelled and returned orders.
- Generate meaningful visualizations.

Revenue Formula:

Revenue = Units × Price × (1 - Discount Percentage / 100)

Only completed orders should contribute to sales revenue.

CUSTOMER REVIEW CLASSIFICATION

Classify all customer reviews into the following categories:

1. Delivery
   Issues related to shipping, tracking and delivery delays.

2. Product Defect
   Issues related to damaged or malfunctioning products.

3. Billing
   Issues related to payments, refunds and incorrect charges.

4. Order Fulfillment
   Issues related to incorrect products or missing items.

5. Positive Feedback
   Customer satisfaction, appreciation and positive experiences.

Students are free to use any classification approach.
Training a machine learning or deep learning model is
not mandatory.

Generate a predictions.csv file containing:

- review_id
- predicted_label

Additional Analysis:

- Identify the most common complaint category.
- Identify products with the highest defect complaint rate.
- Compare customer feedback across product categories.

5. TASK 2 – RAG AND VECTOR DATABASE (25 MARKS)
---------------------------------------------

- Load all documents from the Knowledge_Base folder.
- Perform document chunking.
- Generate embeddings.
- Store embeddings in a vector database.
- Implement semantic similarity search.
- Retrieve relevant document chunks.
- Generate context-aware responses.
- Provide source references.
- Handle questions with insufficient information.

6. TASK 3 – MULTI-AGENT SYSTEM (35 MARKS)
-----------------------------------------

Implement the following agents:

Manager Agent
- Understand user intent.
- Delegate tasks to relevant agents.
- Combine responses.

Data Analyst Agent
- Analyze sales data.
- Calculate business metrics.
- Generate statistical insights.

Classification Agent
- Classify customer reviews.
- Identify complaint patterns.

Knowledge Agent
- Retrieve relevant information using RAG.
- Answer company policy questions.

Recommendation Agent
- Combine findings from other agents.
- Generate actionable business recommendations.

7. SAMPLE USER QUERIES
-----------------------

- What is the total revenue of the company?
- Which product generated the highest revenue?
- Which city has the highest sales?
- Which product has the highest defect complaint rate?
- What is the company's return policy?
- What is the warranty period for earbuds?
- Can a customer return an opened product?
- Which products should management investigate first?
- Analyze customer complaints and recommend improvements.
- Generate an overall business performance summary.

8. SUBMISSION REQUIREMENTS
---------------------------

- Complete source code
- requirements.txt
- predictions.csv
- Data visualizations
- System architecture diagram
- Working RAG implementation
- Working multi-agent system
- README.md with execution instructions
- Live demonstration

9. EVALUATION CRITERIA
-----------------------

Data Analysis and Classification       40 Marks
RAG and Vector Database                25 Marks
Multi-Agent System                     35 Marks

Total                                 100 Marks

10. IMPORTANT INSTRUCTIONS
---------------------------

- Students may use any programming framework or AI provider.
- A graphical user interface is optional.
- Classification labels must match examples.csv exactly.
- Hardcoded responses are not allowed.
- All team members must understand their implementation.
- All datasets and company policies are synthetic and
  intended for educational purposes.
