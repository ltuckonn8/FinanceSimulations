import pandas as pd
import numpy as np
import random
from sklearn.preprocessing import StandardScaler

# Since I don't have any curated data, I created an expanded random inventory dataset for an oil and gas company
np.random.seed(0)
data = {
    'Product ID': [f'Product_{i}' for i in range(1, 901)],
    'Product Category': [random.choice(['Crude Oil', 'Natural Gas', 'Refined Products', 'Chemicals', 'Drilling Equipment']) for _ in range(900)],
    'Demand Rate': np.random.randint(1, 100, 900),
    'Order Cost': np.random.randint(50, 500, 900),
    'Holding Cost': np.random.uniform(1, 10, 900),
    'Unit Cost': np.random.uniform(10, 100, 900),
    'Inventory Quantity (bbl/MMcf)': np.random.randint(-100, 10000, 900),
    'Lead Time': random.randint(1, 7),
    'Last Inventory Update': [pd.Timestamp(np.random.choice(pd.date_range(start='2023-01-01', end='2023-06-30'))) for _ in range(900)],
}

inventory_df = pd.DataFrame(data)

# Setting Pandas options to display all rows and columns
pd.set_option('display.max_rows', 10)
pd.set_option('display.max_columns', None)

# Displaying first random data array
print(inventory_df)

# Step 1: Data Cleaning & Transformation
# Check for missing values
missing_values = inventory_df.isnull().sum()

# Remove duplicate rows + rows with zero/negative inventory
inventory_df.drop_duplicates(inplace=True)
inventory_df = inventory_df[inventory_df['Inventory Quantity (bbl/MMcf)'] > 0]
inventory_df.reset_index(drop=True, inplace=True)

# Displaying cleaned inventory data
print("Cleaned Inventory Data:")
print(inventory_df.head())

# Step 2: Data Transformation by Standardisation
# Standardize 'Inventory Quantity (bbl/MMcf)' using StandardScaler
scaler = StandardScaler()
inventory_df['Inventory Quantity (Standardized)'] = scaler.fit_transform(inventory_df[['Inventory Quantity (bbl/MMcf)']])

# Convert 'Last Inventory Update' to numeric representation (e.g., days since earliest date)
earliest_date = inventory_df['Last Inventory Update'].min()
inventory_df['Days Since Earliest Update'] = (inventory_df['Last Inventory Update'] - earliest_date).dt.days

# Display standardised inventory data
print("Standardised Inventory Data:")
print(inventory_df.head())

# Step 3: Outlier detection for immediate action
# Detect outliers based on the standardized inventory quantity
mean_quantity = inventory_df['Inventory Quantity (Standardized)'].mean()
std_quantity = inventory_df['Inventory Quantity (Standardized)'].std()
inventory_df['Z-Score'] = (inventory_df['Inventory Quantity (Standardized)'] - mean_quantity) / std_quantity
outlier_threshold = 1.7
outliers = inventory_df[abs(inventory_df['Z-Score']) > outlier_threshold]

# Display detected outliers
print("Detected Outliers:")
print(outliers)

# Step 4: Inventory Management Strategy Simulation

# Initialize initial state of inventory (use your own initial data)
initial_inventory = inventory_df.copy()

# Create a DataFrame to store results
results_df = pd.DataFrame(columns=['Strategy', 'Month', 'Monthly Cost', 'Cumulative Cost'])

# Create a dictionary to store total and cumulative costs for each strategy
total_costs = {'JIT': 0, 'EOQ': 0, 'Reorder/Safety': 0, 'ABC': 0}
cumulative_costs = {'JIT': 0, 'EOQ': 0, 'Reorder/Safety': 0, 'ABC': 0}

# Define seasonal demand multipliers for each month (e.g., 1.4 for high-demand months, 1.0 for low-demand months)
seasonal_demand_multipliers = [1.4, 1.2, 1.1, 1.0, 1.0, 1.1]

# Define simulation functions for each strategy
# Simulating JIT strategy
def simulate_jit_strategy(inventory_df, month):
    for index, row in inventory_df.iterrows():
        # Parameters to use
        base_demand = row['Demand Rate']
        holding_cost = row['Holding Cost']
        unit_cost = row['Unit Cost']
        lead_time = row['Lead Time']
        
        # Adjust demand based on seasonal multiplier
        seasonal_multiplier = seasonal_demand_multipliers[month - 1]
        demand = base_demand * seasonal_multiplier
        
        # Calculate order quantity for JIT (order quantity = demand)
        order_quantity = demand
        
        # Update inventory quantity to order quantity
        inventory_df.at[index, 'Inventory Quantity (bbl/MMcf)'] = order_quantity
        
        # Modify monthly holding cost based on order quantity, holding cost, and lead time
        monthly_holding_cost = (order_quantity / 2) * holding_cost * (month / 6)
        inventory_df.at[index, 'Monthly Holding Cost'] = monthly_holding_cost
        
    return inventory_df

# Simulating EOQ strategy
def simulate_eoq_strategy(inventory_df, month):
    for index, row in inventory_df.iterrows():
        # Parameters to use
        base_demand = row['Demand Rate']
        holding_cost = row['Holding Cost']
        unit_cost = row['Unit Cost']
        lead_time = row['Lead Time']
        order_cost = row['Order Cost']
        
        # Adjust demand based on seasonal multiplier
        seasonal_multiplier = seasonal_demand_multipliers[month - 1]
        demand = base_demand * seasonal_multiplier
        
        # Calculate order quantity for EOQ
        eoq = np.sqrt((2 * demand * order_cost) / holding_cost)
        
        # Update inventory quantity to EOQ
        inventory_df.at[index, 'Inventory Quantity (bbl/MMcf)'] = eoq
        
        # Modify monthly holding cost based on order quantity, holding cost, and lead time
        monthly_holding_cost = (eoq / 2) * holding_cost * (month / 6)
        inventory_df.at[index, 'Monthly Holding Cost'] = monthly_holding_cost
        
    return inventory_df

def simulate_reorder_safety_strategy(inventory_df, month):
    for index, row in inventory_df.iterrows():
        # Parameters to use
        base_demand = row['Demand Rate']
        holding_cost = row['Holding Cost']
        unit_cost = row['Unit Cost']
        lead_time = row['Lead Time']
        
        # Adjust demand based on seasonal multiplier
        seasonal_multiplier = seasonal_demand_multipliers[month - 1]
        demand = base_demand * seasonal_multiplier
        
        # Calculate reorder point and safety stock (considering lead time)
        reorder_point = demand * lead_time
        safety_stock = reorder_point - base_demand
        
        # Update reorder point and safety stock columns
        inventory_df.at[index, 'Reorder Point'] = reorder_point
        inventory_df.at[index, 'Safety Stock'] = safety_stock
        
        # Modify monthly holding cost based on safety stock, holding cost, and lead time
        monthly_holding_cost = (safety_stock / 2) * holding_cost * (month / 6)
        inventory_df.at[index, 'Monthly Holding Cost'] = monthly_holding_cost
        
    return inventory_df

def simulate_abc_strategy(inventory_df, month):
    for index, row in inventory_df.iterrows():
        # Parameters to use
        seasonal_multiplier = seasonal_demand_multipliers[month - 1]
        demand = row['Demand Rate'] * seasonal_multiplier
        holding_cost = row['Holding Cost']
        unit_cost = row['Unit Cost']
        lead_time = row['Lead Time']
        category = 'A' if demand > 80 else 'B' if demand > 20 else 'C'
        
        # Modify monthly holding cost based on category and lead time, introducing variability
        if category == 'A':
            monthly_holding_cost = row['Holding Cost'] * 10 * (lead_time / 7) * (month / 6)  # Higher cost for 'A' category
        elif category == 'B':
            monthly_holding_cost = row['Holding Cost'] * 5 * (lead_time / 7) * (month / 6)  # Intermediate cost for 'B' category
        else:
            monthly_holding_cost = row['Holding Cost'] * (lead_time / 7) * (month / 6)  # Lower cost for 'C' category
        
        inventory_df.at[index, 'ABC Category'] = category
        inventory_df.at[index, 'Monthly Holding Cost'] = monthly_holding_cost

    return inventory_df

# Run the simulation for each month up to 6 months
num_months = 7
for month in range(1, num_months + 1):
    # Simulate all four strategies for this month
    strategies = ['JIT', 'EOQ', 'Reorder/Safety', 'ABC']
    
    for strategy in strategies:
        # Create a copy of the initial inventory for this month's simulation
        current_inventory = initial_inventory.copy()
        
        # Simulate the selected strategy for this month
        if strategy == 'JIT':
            current_inventory = simulate_jit_strategy(current_inventory, month)
        elif strategy == 'EOQ':
            current_inventory = simulate_eoq_strategy(current_inventory, month)
        elif strategy == 'Reorder/Safety':
            current_inventory = simulate_reorder_safety_strategy(current_inventory, month)
        elif strategy == 'ABC':
            current_inventory = simulate_abc_strategy(current_inventory, month)
        
        # Calculate monthly holding costs and ordering costs for each product and sum them
        current_inventory['Monthly Holding Cost'] = (current_inventory['Inventory Quantity (bbl/MMcf)'] / 2) * current_inventory['Holding Cost']
        current_inventory['Monthly Ordering Cost'] = (current_inventory['Demand Rate'] / current_inventory['Inventory Quantity (bbl/MMcf)']) * current_inventory['Order Cost']
        total_monthly_cost = current_inventory['Monthly Holding Cost'].sum() + current_inventory['Monthly Ordering Cost'].sum()
        
        # Add the results to the DataFrame
        results_df = results_df.append({'Strategy': strategy, 'Month': month, 'Monthly Cost': total_monthly_cost, 'Cumulative Cost': cumulative_costs[strategy]}, ignore_index=True)
        
        # Update total cost and cumulative cost for the strategy
        total_costs[strategy] += total_monthly_cost
        cumulative_costs[strategy] += total_monthly_cost

# Step 5: Finalising the results

# Calculate and display separate grand total costs for each strategy
for strategy in strategies:
    grand_total_cost = cumulative_costs[strategy]
    results_df = results_df.append({'Strategy': f'Grand Total ({strategy})', 'Month': 'All', 'Monthly Cost': grand_total_cost, 'Cumulative Cost': grand_total_cost}, ignore_index=True)
    
# Setting Pandas options to display all rows and columns
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.options.display.float_format = '{:.2f}'.format

# Display the results (monthly costs and cumulative costs for each strategy)
print(results_df)

# Determine and display which strategy minimizes monthly costs the most
min_cost_strategy = results_df[results_df['Strategy'] != 'Grand Total'].groupby('Strategy')['Cumulative Cost'].max().idxmin()
min_cost_value = results_df.loc[results_df['Strategy'] == min_cost_strategy, 'Cumulative Cost'].values[0]
print(f"The strategy that minimizes monthly costs the most is '{min_cost_strategy}' with a cumulative cost of {min_cost_value:.2f}")



