from rich import print

import json

with open("company.json", "r", encoding="utf-8") as file:
    data = json.load(file)



x = data[0].get('questions')[1]

y = ['title','problem_statement','sandbox_ddl', 'sandbox_seed_data' , 'gold_standard_sql']

for i in y:
    print(f'{i} : {x.get(i)}\n')
    

