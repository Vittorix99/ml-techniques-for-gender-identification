
import os
import re
import sys
import importlib.util

def list_lab_scripts(directory):
    def extract_number(file):
        match = re.search(r'lab(\d+)', file)
        return int(match.group(1)) if match else float('inf')

    files = [file for file in os.listdir(directory) if file.endswith('.py')]
    sorted_files = sorted(files, key=extract_number)
    return sorted_files

def execute_script(module_name, directory, output_file):
    """Dynamically load and execute a function from a Python script, redirecting output."""
    file_path = os.path.join(directory, module_name)
    module_name = module_name.split('.')[0]

    if directory not in sys.path:
        sys.path.insert(0, directory)

    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    
    # Redirect output to file
    original_stdout = sys.stdout
    try:
        with open(output_file, 'w') as f:
            sys.stdout = f
            func = getattr(module, module_name, None)
            if func and callable(func):
                func()
            else:
                print(f"No callable function {module_name}() found in {module_name}.py")
    finally:
        sys.stdout = original_stdout

def main():
    script_dir = 'scripts'
    results_dir = 'results'
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    
    lab_files = list_lab_scripts(script_dir)
    if not lab_files:
        print("No lab scripts found in the directory.")
        return

    print("Available lab scripts:")
    for i, file in enumerate(lab_files, start=1):
        print(f"{i}. {file}")
    
    try:
        choice = int(input("Enter the number of the lab script you want to execute: "))
        if choice < 1 or choice > len(lab_files):
            print("Invalid choice. Please select a valid number.")
            return
    except ValueError:
        print("Invalid input. Please enter a numerical value.")
        return

    script_to_execute = lab_files[choice - 1]
    output_path = os.path.join(results_dir, f"{script_to_execute.split('.')[0]}.txt")
    print(f"Executing {script_to_execute} and saving output to {output_path}...")
    execute_script(script_to_execute, script_dir, output_path)

if __name__ == '__main__':
    main()

