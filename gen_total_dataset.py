import pandas as pd
import os
import csv
import io

def filter_git_metadata(lines):
    # Filter out Git LFS and merge conflict metadata lines.
    filtered_lines = [
        line for line in lines
        if not (line.startswith('<<<<<<< ') or
                line.startswith('=======') or
                line.startswith('>>>>>>> ') or
                line.startswith('version https://git-lfs.github.com/spec/v1') or
                line.startswith('oid sha256:') or
                line.startswith('size '))
    ]
    return filtered_lines

def clean_and_read_csv(file_path):
    # Read and clean CSV file, removing Git metadata.
    try:
        # Read raw content
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Split into lines and filter out metadata
        lines = content.splitlines()
        cleaned_lines = filter_git_metadata(lines)
        
        # Create StringIO buffer from cleaned content
        cleaned_content = '\n'.join(cleaned_lines)
        csv_buffer = io.StringIO(cleaned_content)
        
        # Read CSV data
        df = pd.read_csv(csv_buffer)
        return df
        
    except Exception as e:
        print(f"Error reading file {file_path}: {e}")
        return None

def process_csv_file(file_path):
    # Process a single CSV file into cleaned DataFrame.
    df = clean_and_read_csv(file_path)
    if df is None:
        return None
    
    # Create input and output columns
    input_columns = [col for col in df.columns if col != 'Label']
    df_cleaned = pd.DataFrame()
    df_cleaned['input'] = df[input_columns].astype(str).agg(' '.join, axis=1)
    df_cleaned['output'] = df['Label']
    
    # Convert labels to integers
    df_cleaned['output'] = df_cleaned['output'].replace({'Normal': 0, 'Attack': 1}).astype(int)
    
    return df_cleaned

def balance_dataset(df, attack_ratio=0.40, normal_ratio=0.60):
    # Balance dataset according to specified ratios.
    if attack_ratio == 0 or normal_ratio == 0:
        print("Attack or normal ratios cannot be zero. Balancing not applied.")
        return df
    
    # Separate attack and normal samples
    df_attack = df[df['output'] == 1]
    df_normal = df[df['output'] == 0]
    
    num_attack = len(df_attack)
    num_normal = len(df_normal)
    
    # Calculate target counts
    k_max_attack = num_attack / attack_ratio if attack_ratio > 0 else float('inf')
    k_max_normal = num_normal / normal_ratio if normal_ratio > 0 else float('inf')
    k_max = min(k_max_attack, k_max_normal)
    
    target_attack_count = int(k_max * attack_ratio)
    target_normal_count = int(k_max * normal_ratio)
    
    print(f"Target 'Attack' (1) count: {target_attack_count}")
    print(f"Target 'Normal' (0) count: {target_normal_count}")
    
    # Sample from each class
    sampled_attack_df = df_attack.sample(n=min(target_attack_count, num_attack), random_state=42) if target_attack_count > 0 else pd.DataFrame(columns=df_attack.columns)
    sampled_normal_df = df_normal.sample(n=min(target_normal_count, num_normal), random_state=42) if target_normal_count > 0 else pd.DataFrame(columns=df_normal.columns)
    
    # Combine and shuffle
    balanced_df = pd.concat([sampled_attack_df, sampled_normal_df], ignore_index=True)
    balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return balanced_df

def generate_csv(base_folder="Datasets/IDS/", attack_ratio=0.40, normal_ratio=0.60):
    # Generate balanced dataset from CSV files in base folder.
    # Find all CSV files
    csv_files = [f for f in os.listdir(base_folder) if f.endswith('.csv')]
    if not csv_files:
        print(f"No CSV files found in the folder: {base_folder}")
        return None

    print(f"Found {len(csv_files)} CSV files")
    
    # Process all CSV files
    all_cleaned_dfs = []
    for csv_file in csv_files:
        file_path = os.path.join(base_folder, csv_file)
        print(f"Processing: {file_path}")

        df_cleaned = process_csv_file(file_path)
        if df_cleaned is not None:
            all_cleaned_dfs.append(df_cleaned)
    
    if not all_cleaned_dfs:
        print("No valid data processed to be saved.")
        return None

    # Combine all dataframes
    final_cleaned_df = pd.concat(all_cleaned_dfs, ignore_index=True)
    print(f"\nCombined dataset before balancing. Total rows: {len(final_cleaned_df)}")
    print("Label distribution before balancing:")
    print(final_cleaned_df['output'].value_counts())

    # Balance the dataset
    balanced_df = balance_dataset(final_cleaned_df, attack_ratio, normal_ratio)
    
    # Save to file
    output_filepath = "dataset.csv"
    balanced_df.to_csv(output_filepath, quoting=csv.QUOTE_NONNUMERIC, index=False)
    print(f"\nOperation completed! The balanced dataset has been saved to: {output_filepath}")
    print("Label distribution after balancing:")
    print(balanced_df['output'].value_counts())
    
    return output_filepath

def create_subset_dataset(source_filepath, percentage=0.05, attack_ratio=0.40, normal_ratio=0.60):
    # Create a subset dataset from source file.
    print(f"\nCreating subset dataset from file: {source_filepath}")

    df = pd.read_csv(source_filepath)

    # Separate attack and normal samples
    df_attack = df[df['output'] == 1]
    df_normal = df[df['output'] == 0]

    num_attack_total = len(df_attack)
    num_normal_total = len(df_normal)

    # Calculate target counts for subset
    total_target_rows = int(len(df) * percentage)
    target_attack_count = int(total_target_rows * attack_ratio)
    target_normal_count = int(total_target_rows * normal_ratio)

    print(f"Target 'Attack' (1) count for subset: {target_attack_count}")
    print(f"Target 'Normal' (0) count for subset: {target_normal_count}")

    # Sample from each class
    sampled_attack_df = df_attack.sample(n=min(target_attack_count, num_attack_total), random_state=42) if target_attack_count > 0 else pd.DataFrame(columns=df_attack.columns)
    sampled_normal_df = df_normal.sample(n=min(target_normal_count, num_normal_total), random_state=42) if target_normal_count > 0 else pd.DataFrame(columns=df_normal.columns)

    # Combine and shuffle
    df_subset = pd.concat([sampled_attack_df, sampled_normal_df], ignore_index=True)
    df_subset = df_subset.sample(frac=1, random_state=42).reset_index(drop=True)

    # Save subset
    subset_output_filepath = "dataset_subset.csv"
    df_subset.to_csv(subset_output_filepath, quoting=csv.QUOTE_NONNUMERIC, index=False)
    print(f"Dataset subset ({percentage*100:.0f}%) created and saved to: {subset_output_filepath}")
    print("Label distribution in the subset:")
    print(df_subset['output'].value_counts())
    
    return subset_output_filepath

if __name__ == "__main__":
    final_dataset_path = generate_csv(base_folder="Datasets/IDS/", attack_ratio=0.40, normal_ratio=0.60)
    if final_dataset_path:
        create_subset_dataset(final_dataset_path, percentage=0.20, attack_ratio=0.40, normal_ratio=0.60)
    else:
        print("Could not create the final dataset. The subset will not be created.")