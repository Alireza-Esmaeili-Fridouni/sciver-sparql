import os
import json
import ssl
import certifi
from openai import OpenAI
import time
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from tqdm import tqdm
import torch
import gc
import re

def load_text(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def load_json(file_path: str):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)
    
    
def save_json(data, file_path: str, indent: int = 4):
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)
        

    
def build_zeroshot_prompt(claim, ontology):
    prompt = f"""You are an expert in semantic claim verification.

Your task is to determine whether a natural language claim is supported by the given ontology (knowledge graph in Turtle format).

Rules:
1. You must ONLY use information available in the ontology.
2. Respect domain, range, and direction of properties.
3. Do not invent predicates, relations, or assume implicit knowledge.
4. Return true if the entire claim is supported by the ontology; otherwise, return false.
5. Output only a single boolean value: true or false. Do not provide explanations.

Claim:
"{claim}"

Ontology:
{ontology}

Answer with exactly one word: true or false.
"""
    return prompt


# Point Python SSL to certifi's CA bundle
os.environ["SSL_CERT_FILE"] = certifi.where()
ssl._create_default_https_context = ssl.create_default_context(cafile=certifi.where())


OPENAI_KEY = "..."
HUGGING_FACE_TOKEN =  '...'


client = OpenAI(api_key=OPENAI_KEY)

            
def call_openai_llm(messages, model, temperature):
    functions = [{
        "type": "function",
        "function": {
            "name": "verify_claim",
            "description": "Determine whether the natural language claim is supported by the given ontology.",
            "parameters": {
                "type": "object",
                "properties": {
                    "boolean": {
                        "type": "boolean",
                        "description": "True if the entire claim is supported by the ontology; otherwise false."
                    }
                },
                "required": ["boolean"]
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
                tool_choice={"type": "function", "function": {"name": "verify_claim"}}
            )
            tool_calls = response.choices[0].message.tool_calls
            if not tool_calls:
                raise ValueError("No tool call returned.")
            args = json.loads(tool_calls[0].function.arguments)
            result = args["boolean"]

            if type(result) is not bool:
                raise ValueError("Invalid boolean response.")
            return result
        
        except Exception as e:
            print(f"Error: {e}, retrying in 5 seconds...")
            time.sleep(5)

def call_local_llm(messages, model, tokenizer):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encoded_data = tokenizer([text], return_tensors="pt").to(model.device)
    generated_ids = model.generate(**encoded_data, max_new_tokens=512)
    generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(encoded_data.input_ids, generated_ids)]
    return tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

def is_strict_format(response):
    if type(response) is bool:
        return True
    return isinstance(response, str) and response.strip().lower() in ("true", "false")

def parse_boolean(response):  
    if type(response) is bool:
        return response

    if not isinstance(response, str):
        return None

    response = re.sub(r"<think>.*?(</think>|$)", "", response, flags=re.S | re.I)
    response = response.strip().lstrip("`*\"' ").lower()

    match = re.match(r"(true|false)\b", response)
    if match:
        return match.group(1) == "true"
    
    found = re.findall(r"\b(true|false)\b", response)
    if found:
        return found[-1] == "true"

    return None
    

def build_input(claim, ontology):
    prompt = build_zeroshot_prompt(claim, ontology)
    return prompt
    

def claim_to_boolean(claim, ontology, model, model_name, prompt_type="zeroshot", tokenizer=None, temperature=0.0):
    
    filled_prompt = build_input(claim, ontology)
    
    if model_name.startswith("gpt"):
        messages = [{"role": "user", "content": filled_prompt}]
        return call_openai_llm(messages, model, temperature)
    else:
        messages = [
            {"role": "system", "content": "You are an expert in semantic claim verification."},
            {"role": "user", "content": filled_prompt}
        ]
        return call_local_llm(messages, model, tokenizer)
    
    

models=[
       'gpt-4.1-mini',  
        "tiiuae/Falcon3-10B-Instruct", 
        "Qwen/Qwen3-14B",
        "meta-llama/Llama-3.3-70B-Instruct", 
        "microsoft/Phi-4-mini-instruct",
        "Qwen/Qwen3-Coder-30B-A3B-Instruct"
]

prompt_type = ['zeroshot']

root_dir = 'data'
results_dir = 'results-baseline'
os.makedirs(results_dir, exist_ok=True)


for model_name in models:
    dataset = {}
    if not model_name.startswith("gpt"):
        set_seed(42)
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
    
    for sample_dir in tqdm(os.listdir(root_dir)):


        if '.ipynb' in sample_dir:
            continue
        # if int(sample_dir.split("-")[0]) < 50:
        #     continue

        sample_id = sample_dir

        # query = load_text(os.path.join(root_dir, sample_dir, sample_dir+".txt"))

        claim_dict = load_json(os.path.join(root_dir, sample_dir, 'claim.json'))

        claim = claim_dict['claim']

        label = claim_dict['label']

        ontology = load_text(os.path.join(root_dir, sample_dir, sample_dir.split("-")[-1].replace(".", "_") + ".ttl"))

        error = None
        try:
            response = claim_to_boolean(claim=claim, ontology=ontology, prompt_type=prompt_type[0], 
                                        model_name=model_name, model=model, tokenizer=tokenizer)
            parsed_response = parse_boolean(response)
        except Exception as e:
            response = None
            parsed_response = None
            error = str(e)
            
        dataset[sample_id] = {
            "ontology": ontology,
            "claim": claim,
            "label": label,
            "llm-response": response,
            "parsed-response": parsed_response,
            "valid-output-format": parsed_response is not None,
            "strict-output-format": is_strict_format(response),
            "correct-prediction": (
                parsed_response is not None
             and parsed_response == label
            ),
            "llm-eval": parsed_response if parsed_response is not None else False,
            "error": error
        }
        # break

        save_json(dataset, os.path.join(results_dir,prompt_type[0] + '-' + output_path))
    
    if not model_name.startswith("gpt"):
            del model, tokenizer
            gc.collect()
            torch.cuda.empty_cache()
