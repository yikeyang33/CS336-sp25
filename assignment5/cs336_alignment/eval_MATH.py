import json
import os
from typing import Callable, List, Tuple
from vllm import LLM, SamplingParams
import torch

from cs336_alignment.drgrpo_grader import r1_zero_reward_fn

def load_math_examples(file_path: str) -> Tuple[List[str], List[str]]:
    """
    Loads the MATH validation examples from the given file path, separating problems and solutions.

    :param file_path: Path to the MATH validation JSONL file
    :return: A tuple containing two lists: one with questions and one with solutions.
    """
    problems = []
    solutions = []

    with open(file_path, 'r') as file:
        for line in file:
            example = json.loads(line)
            problems.append(example['problem']) 
            solutions.append(example['answer'])
    
    return problems, solutions

def format_prompts(probs: List[str]) -> List[str]:
    """
    Formats the math questions into the prompting style for the model.
    
    :param examples: List of math questions
    :return: List of formatted prompts
    """
    formatted_prompts = []
    for question in probs:
        formatted_prompt = f"A conversation between User and Assistant. The User asks a question, and the Assistant solves it. The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. The reasoning process is enclosed within <think> </think> and answer is enclosed within <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\nUser: {question}\nAssistant: <think>\n"
        formatted_prompts.append(formatted_prompt)
    return formatted_prompts

def evaluate_vllm(
    vllm_model: LLM,
    reward_fn: Callable[[str, str], dict[str, float]],
    prompts: List[str],
    eval_sampling_params: SamplingParams,
    solutions: List[str],
    output_dir: str = "/home/yangyike/self-learning/cs336/assignment5-alignment/cs336_alignment/scripts/outputs",
    tag: str = "benchmark",
) -> dict:
    """
    Evaluate the language model on a list of prompts, compute evaluation metrics, and serialize results to disk.
    
    :param vllm_model: The vLLM model to evaluate
    :param reward_fn: A reward function to evaluate the model's output
    :param prompts: A list of prompts to evaluate
    :param eval_sampling_params: Sampling parameters for generation
    """
    results = []
    
    answers = vllm_model.generate(prompts, sampling_params=eval_sampling_params)

    total_format_reward = 0.0
    total_answer_reward = 0.0
    
    # Process each prompt
    for i, prompt in enumerate(prompts):
        # Parse the generated output to extract the answer
        generated_answer = answers[i].outputs[0].text

        # Assume we have the ground truth (for evaluation)
        ground_truth = solutions[i]  # Replace with actual ground truth for comparison
        
        # Evaluate the output using the reward function
        reward = reward_fn(generated_answer, ground_truth)

        # accumulate
        format_r = reward.get("format_reward", 0.0)
        answer_r = reward.get("answer_reward", 0.0)

        total_format_reward += format_r
        total_answer_reward += answer_r
        
        # Store the prompt, output, and reward
        results.append({
            'prompt': prompt,
            'generated_answer': generated_answer,
            'ground_truth': ground_truth,
            'reward': reward
        })
        '''		
        if i % 100 == 0:
            print(i)
            print(prompt)
            print(generated_answer)
        '''
    
    # Serialize results to disk
    os.makedirs(output_dir, exist_ok=True)
    output_file_path = os.path.join(output_dir, f"{tag}.jsonl")

    with open(output_file_path, 'w') as output_file:
        for result in results:
            output_file.write(json.dumps(result) + '\n')

    print(f"Evaluation results saved to {output_file_path}")

    n = len(prompts)
    avg_format_reward = total_format_reward / n
    avg_answer_reward = total_answer_reward / n

    accuracy = sum(
        1 for r in results if r["reward"].get("format_reward", 0) == 1 and r["reward"].get("answer_reward", 0) == 1
    ) / n


    summary = {
        "eval/avg_format_reward": avg_format_reward,
        "eval/avg_answer_reward": avg_answer_reward,
        "eval/accuracy": accuracy
    }

    return summary
    
def main():
	os.environ["CUDA_VISIBLE_DEVICES"] = "6"
	# Define the evaluation parameters
	sampling_params = SamplingParams(
		temperature=1.0,
		top_p=1.0,
		max_tokens=1024,
		stop=["</answer>"],
		include_stop_str_in_output=True
	)

	# Load the validation examples
	validation_file_path = '/home/yangyike/self-learning/cs336/assignment5-alignment/data/MATH/test.jsonl'
	probs, sols = load_math_examples(validation_file_path)

	# Format the examples as prompts
	prompts = format_prompts(probs)

	# Initialize the vLLM model (assuming this is already set up)
	vllm_model = LLM('/home/yangyike/models/Qwen/Qwen2.5-Math-1.5B')

	# Evaluate the model
	evaluate_vllm(vllm_model, r1_zero_reward_fn, prompts, sampling_params, sols)

if __name__ == "__main__":
    main()
