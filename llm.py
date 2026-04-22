import os
import json

def load_text(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def load_json(file_path: str):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)
    
    
def save_json(data, file_path: str, indent: int = 4):
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)
        
        
EXAMPLE_ONTOLOGY = load_text("example/2410_18100v1.ttl")

    
def build_zeroshot_prompt(claim, ontology):
    prompt = f"""You are an expert semantic query compiler.

Your task is to translate a natural language claim into a SPARQL ASK query
that verifies whether the claim is supported by the given ontology.

Rules:
1. You must ONLY use classes and properties that exist in the ontology.
2. Respect domain, range, and direction of properties.
3. Do not invent predicates, relations, or assume implicit knowledge.

Claim:
"{claim}"

Ontology:
{ontology}
"""
    return prompt



def build_fewshot_prompt(claim, ontology):
    prompt = f"""You are an expert in SPARQL query generation for claim verification.

Your task:
Given a natural language claim and an RDF/OWL ontology (in Turtle format), generate a SPARQL ASK query that verifies whether the claim is TRUE based on the ontology.

Rules:
1. Always generate an ASK query (boolean output).
2. Use aggregation functions (e.g., AVG, SUM, COUNT) when the claim involves numerical comparisons or statistics.
3. Use FILTER to enforce exact conditions stated in the claim.
4. Carefully map entities and relations from the claim to ontology IRIs.
5. If the claim involves comparison (>, <, =), reflect it in FILTER.
6. If the claim involves averages or computed values, use a SELECT subquery inside ASK.
7. Ensure variables are correctly scoped (e.g., ?v1, ?v2).
8. Do not return explanations. Only output the SPARQL query.

---

###  Example Ontology:

{EXAMPLE_ONTOLOGY}

---

### Example 1

Claim:
Directly Mapped Cursor studies achieve an average WPM of 17.3, compared to an average of 11.4 WPM for Direct Touch studies.

SPARQL:
'''
PREFIX : <http://www.semanticweb.org/administrator/ontologies/2026/3/ont2410_18100v1#>

ASK {{
  {{
    SELECT (AVG(?v1) AS ?avg1) (AVG(?v2) AS ?avg2)
    WHERE {{
      {{ ?o1 :entryMethod :DirectlyMappedCursor ; :hasValue ?v1 . }}
      UNION
      {{ ?o2 :entryMethod :DirectTouch ; :hasValue ?v2 . }}
    }}
  }}
  FILTER (?avg1 = 17.3 && ?avg2 = 11.4)
}}
'''
---

### Example 2 

Claim:
Directly Mapped Cursor has a higher average WPM than Direct Touch.

SPARQL:
'''
PREFIX : <http://www.semanticweb.org/administrator/ontologies/2026/3/ont2410_18100v1#>

ASK {{
  {{
    SELECT (AVG(?v1) AS ?avg1) (AVG(?v2) AS ?avg2)
    WHERE {{
      {{ ?o1 :entryMethod :DirectlyMappedCursor ; :hasValue ?v1 . }}
      UNION
      {{ ?o2 :entryMethod :DirectTouch ; :hasValue ?v2 . }}
    }}
  }}
  FILTER (?avg1 > ?avg2)
}}
'''
---

### Example 3 

Claim:
There exists an observation using Indirectly Mapped Cursor.

SPARQL:
'''
PREFIX : <http://www.semanticweb.org/administrator/ontologies/2026/3/ont2410_18100v1#>

ASK {{
  ?o :entryMethod :IndirectlyMappedCursor .
}}
'''
---

### Example 4 (Exact value check)

Claim:
There is an observation with value 20.6 for Directly Mapped Cursor.

SPARQL:
'''
PREFIX : <http://www.semanticweb.org/administrator/ontologies/2026/3/ont2410_18100v1#>

ASK {{
  ?o :entryMethod :DirectlyMappedCursor ;
     :hasValue 20.6 .
}}
'''
---



Claim:
{claim}

Ontology:
{ontology}

"""
    return prompt


def build_twofewshot_prompt(claim, ontology):
    prompt = f"""You are an expert in SPARQL query generation for claim verification.

Your task:
Given a natural language claim and an RDF/OWL ontology (in Turtle format), generate a SPARQL ASK query that verifies whether the claim is TRUE based on the ontology.

Rules:
1. Always generate an ASK query (boolean output).
2. Use aggregation functions (e.g., AVG, SUM, COUNT) when the claim involves numerical comparisons or statistics.
3. Use FILTER to enforce exact conditions stated in the claim.
4. Carefully map entities and relations from the claim to ontology IRIs.
5. If the claim involves comparison (>, <, =), reflect it in FILTER.
6. If the claim involves averages or computed values, use a SELECT subquery inside ASK.
7. Ensure variables are correctly scoped (e.g., ?v1, ?v2).
8. Do not return explanations. Only output the SPARQL query.

---

###  Example Ontology:

{EXAMPLE_ONTOLOGY}

---

### Example 1

Claim:
Directly Mapped Cursor studies achieve an average WPM of 17.3, compared to an average of 11.4 WPM for Direct Touch studies.

SPARQL:
'''
PREFIX : <http://www.semanticweb.org/administrator/ontologies/2026/3/ont2410_18100v1#>

ASK {{
  {{
    SELECT (AVG(?v1) AS ?avg1) (AVG(?v2) AS ?avg2)
    WHERE {{
      {{ ?o1 :entryMethod :DirectlyMappedCursor ; :hasValue ?v1 . }}
      UNION
      {{ ?o2 :entryMethod :DirectTouch ; :hasValue ?v2 . }}
    }}
  }}
  FILTER (?avg1 = 17.3 && ?avg2 = 11.4)
}}
'''
---

### Example 2 

Claim:
Directly Mapped Cursor has a higher average WPM than Direct Touch.

SPARQL:
'''
PREFIX : <http://www.semanticweb.org/administrator/ontologies/2026/3/ont2410_18100v1#>

ASK {{
  {{
    SELECT (AVG(?v1) AS ?avg1) (AVG(?v2) AS ?avg2)
    WHERE {{
      {{ ?o1 :entryMethod :DirectlyMappedCursor ; :hasValue ?v1 . }}
      UNION
      {{ ?o2 :entryMethod :DirectTouch ; :hasValue ?v2 . }}
    }}
  }}
  FILTER (?avg1 > ?avg2)
}}
'''
---


Claim:
{claim}

Ontology:
{ontology}

"""
    return prompt

import os
import ssl
import certifi
# Point Python SSL to certifi's CA bundle
os.environ["SSL_CERT_FILE"] = certifi.where()
ssl._create_default_https_context = ssl.create_default_context(cafile=certifi.where())

from openai import OpenAI
import time
from transformers import AutoModelForCausalLM, AutoTokenizer

OPENAI_KEY = "..."
HUGGING_FACE_TOKEN =  '...'


client = OpenAI(api_key=OPENAI_KEY)

def openai_parser(text):
    functions = [{
        "type": "function",
        "function": {
            "name": "sparql",
            "description": "Extract the COMPLETE SPARQL ASK query from the text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sparql_query": {
                        "type": "string",
                        "description": "Full SPARQL ASK query INCLUDING all PREFIX declarations at the top.",
                        "pattern": r"(?is)^PREFIX\s.+ASK\s+WHERE\s*\{"
                    }
                },
                "required": ["sparql_query"]
            }
        }
    }]
    while True:
        try:
            response = client.chat.completions.create(
                model='gpt-4.1-mini',
                messages=[{"role": "user", "content": text}],
                tools=functions
            )

            tool_calls = response.choices[0].message.tool_calls
            args = json.loads(tool_calls[0].function.arguments)
            return args["sparql_query"]
        
        except Exception as e:
            print(f"Error: {e}, retrying in 5 seconds...")
            time.sleep(5)
            
def call_openai_llm(messages, model, temperature):
    functions = [{
        "type": "function",
        "function": {
            "name": "generate_sparql_ask",
            "description": "Translate a natural language claim into a SPARQL ASK query that checks if the claim is supported by the given ontology.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sparql_query": {
                        "type": "string",
                        "description": "SPARQL ASK query generated to verify the claim."
                    }
                },
                "required": ["sparql_query"]
            }
        }
    }]
    while True:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                tools=functions,
                tool_choice={"type": "function", "function": {"name": "generate_sparql_ask"}}
            )
            tool_calls = response.choices[0].message.tool_calls
            args = json.loads(tool_calls[0].function.arguments)
            return args["sparql_query"]
        
        except Exception as e:
            print(f"Error: {e}, retrying in 5 seconds...")
            time.sleep(5)

def call_local_llm(messages, model, tokenizer):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encoded_data = tokenizer([text], return_tensors="pt").to(model.device)
    generated_ids = model.generate(**encoded_data, max_new_tokens=512)
    generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(encoded_data.input_ids, generated_ids)]
    return tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    

def build_input(claim, ontology, prompt_type, model):
    if prompt_type == 'zeroshot':
        prompt = build_zeroshot_prompt(claim, ontology)
    if prompt_type == 'fewshot':
        prompt = build_fewshot_prompt(claim, ontology)
    if prompt_type == 'twofewshot':
        prompt = build_twofewshot_prompt(claim, ontology)
    return prompt
    

def claim_to_sparql(claim, ontology, model, model_name, prompt_type, tokenizer=None, temperature=0.0):
    
    filled_prompt = build_input(claim, ontology, prompt_type, model)
    
    if model_name.startswith("gpt"):
        messages = [{"role": "user", "content": filled_prompt}]
        return call_openai_llm(messages, model, temperature)
    else:
        messages = [
            {"role": "system", "content": "You are an expert semantic query compiler."},
            {"role": "user", "content": filled_prompt}
        ]
        return call_local_llm(messages, model, tokenizer)
    
    
from tqdm import tqdm

models=[
       'gpt-4.1-mini',  
        "tiiuae/Falcon3-10B-Instruct", 
        "Qwen/Qwen3-14B",
        "meta-llama/Llama-3.3-70B-Instruct", 
        "microsoft/Phi-4-mini-instruct",
        "Qwen/Qwen3-Coder-30B-A3B-Instruct"
]

prompt_types = [
    'zeroshot', 
    'fewshot',  
    'twofewshot'
]

root_dir = 'data'

dataset = {}

for model_name in models:
    if not model_name.startswith("gpt"):
        model = AutoModelForCausalLM.from_pretrained(
                model_name,
                token = HUGGING_FACE_TOKEN,
                device_map = "balanced"
            )
        tokenizer = AutoTokenizer.from_pretrained(model_name, token=HUGGING_FACE_TOKEN)
        output_path = model_name.split("/")[-1]+".json"
    else:
        tokenizer = None
        model =  model_name
        output_path = model_name+".json"
    
    for prompt_type in prompt_types:
        for sample_dir in tqdm(os.listdir(root_dir)):


            if '.ipynb' in sample_dir:
                continue
            # if int(sample_dir.split("-")[0]) < 50:
            #     continue

            sample_id = sample_dir

            query = load_text(os.path.join(root_dir, sample_dir, sample_dir+".txt"))

            claim_dict = load_json(os.path.join(root_dir, sample_dir, 'claim.json'))



            claim = claim_dict['claim']

            label = claim_dict['label']

            ontology = load_text(os.path.join(root_dir, sample_dir, sample_dir.split("-")[-1].replace(".", "_") + ".ttl"))

            response = claim_to_sparql(claim=claim, ontology=ontology, prompt_type=prompt_type, 
                                       model_name=model_name, model=model, tokenizer=tokenizer)
            dataset[sample_id] = {
                "query": query,
                "claim": claim,
                "label": label,
                "ontology": ontology,
                "llm-response": response,
                "parsed-response": openai_parser(response) if not model_name.startswith("gpt") else response
            }
            # break

        save_json(dataset, 'results/'+prompt_type+'-'+output_path)
