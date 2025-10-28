"""
Author: Joon Sung Park (joonspk@stanford.edu)

File: gpt_structure.py
Description: Wrapper functions for calling OpenAI APIs. Updated for openai==2.6.1.
"""
import json
import os
import random
import time
from typing import Any, Callable, Dict, Optional, Type, TypeVar

import openai
from openai import OpenAI
from openai.types.chat import ChatCompletion
from pydantic import BaseModel

from utils import *  # expects openai_api_key or env var OPENAI_API_KEY

from dotenv import load_dotenv

load_dotenv()

# Type variable for Pydantic models
T = TypeVar('T', bound=BaseModel)


# =========================[ CLIENT SETUP ]=========================

# Prefer env var. Fall back to imported openai_api_key if provided.
_api_key = os.getenv("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY", None) or locals().get("openai_api_key")
client = OpenAI(api_key=_api_key)

DEFAULT_CHAT_MODEL = "gpt-4.1-mini"
DEFAULT_GPT4_MODEL = "gpt-4.1"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"

# =========================[ HELPERS ]==============================

def temp_sleep(seconds: float = 0.1) -> None:
  time.sleep(seconds)


def _first_choice_text_from_chat(completion: ChatCompletion) -> str:
  return completion.choices[0].message.content or ""


def _chat_create(messages, model=DEFAULT_CHAT_MODEL, **kwargs) -> ChatCompletion:
  return client.chat.completions.create(model=model, messages=messages, **kwargs)


# =========================[ SIMPLE CALLS ]=========================

def ChatGPT_single_request(prompt: str) -> str:
  temp_sleep()
  completion = _chat_create(
    model=DEFAULT_CHAT_MODEL,
    messages=[{"role": "user", "content": prompt}],
  )
  return _first_choice_text_from_chat(completion)


# ============================================================================
# #####################[SECTION 1: CHATGPT-4 STRUCTURE] ######################
# ============================================================================

def GPT4_request(prompt: str) -> str:
  """
  Given a prompt, call a GPT-4 class model and return a response.
  """
  temp_sleep()
  try:
    completion = _chat_create(
      model=DEFAULT_GPT4_MODEL,
      messages=[{"role": "user", "content": prompt}],
    )
    return _first_choice_text_from_chat(completion)
  except Exception as e:
    print("ChatGPT ERROR", repr(e))
    return "ChatGPT ERROR"


def ChatGPT_request(prompt: str) -> str:
  """
  Given a prompt, call a chat model and return a response.
  """
  try:
    completion = _chat_create(
      model=DEFAULT_CHAT_MODEL,
      messages=[{"role": "user", "content": prompt}],
    )
    return _first_choice_text_from_chat(completion)
  except Exception as e:
    print("ChatGPT ERROR", repr(e))
    return "ChatGPT ERROR"


def GPT4_safe_generate_response(
  prompt: str,
  example_output: Any,
  special_instruction: str,
  repeat: int = 3,
  fail_safe_response: str = "error",
  func_validate: Optional[Callable[..., bool]] = None,
  func_clean_up: Optional[Callable[..., str]] = None,
  verbose: bool = False,
) -> Any:
  prompt_wrapped = 'GPT-4 Prompt:\n"""\n' + prompt + '\n"""\n'
  prompt_wrapped += f"Output the response to the prompt above in json. {special_instruction}\n"
  prompt_wrapped += "Example output json:\n"
  prompt_wrapped += '{"output": "' + str(example_output) + '"}'

  if verbose:
    print("CHAT GPT PROMPT")
    print(prompt_wrapped)

  for i in range(repeat):
    try:
      curr_gpt_response = GPT4_request(prompt_wrapped).strip()
      end_index = curr_gpt_response.rfind('}') + 1
      curr_gpt_response = curr_gpt_response[:end_index]
      curr_gpt_response = json.loads(curr_gpt_response)["output"]

      if func_validate is None or func_validate(curr_gpt_response, prompt=prompt_wrapped):
        return curr_gpt_response if func_clean_up is None else func_clean_up(curr_gpt_response, prompt=prompt_wrapped)

      if verbose:
        print("---- repeat count:", i, curr_gpt_response)
        print("~~~~")
    except Exception:
      pass

  return fail_safe_response


def ChatGPT_safe_generate_response(
  prompt: str,
  example_output: Any,
  special_instruction: str,
  repeat: int = 3,
  fail_safe_response: str = "error",
  func_validate: Optional[Callable[..., bool]] = None,
  func_clean_up: Optional[Callable[..., str]] = None,
  verbose: bool = False,
) -> Any:
  prompt_wrapped = '"""\n' + prompt + '\n"""\n'
  prompt_wrapped += f"Output the response to the prompt above in json. {special_instruction}\n"
  prompt_wrapped += "Example output json:\n"
  prompt_wrapped += '{"output": "' + str(example_output) + '"}'

  if verbose:
    print("CHAT GPT PROMPT")
    print(prompt_wrapped)

  for i in range(repeat):
    try:
      curr_gpt_response = ChatGPT_request(prompt_wrapped).strip()
      end_index = curr_gpt_response.rfind('}') + 1
      curr_gpt_response = curr_gpt_response[:end_index]
      curr_gpt_response = json.loads(curr_gpt_response)["output"]

      if func_validate is None or func_validate(curr_gpt_response, prompt=prompt_wrapped):
        return curr_gpt_response if func_clean_up is None else func_clean_up(curr_gpt_response, prompt=prompt_wrapped)

      if verbose:
        print("---- repeat count:", i, curr_gpt_response)
        print("~~~~")
    except Exception:
      pass

  return fail_safe_response


def ChatGPT_safe_generate_response_OLD(
  prompt: str,
  repeat: int = 3,
  fail_safe_response: str = "error",
  func_validate: Optional[Callable[..., bool]] = None,
  func_clean_up: Optional[Callable[..., str]] = None,
  verbose: bool = False,
) -> Any:
  if verbose:
    print("CHAT GPT PROMPT")
    print(prompt)

  for i in range(repeat):
    try:
      curr_gpt_response = ChatGPT_request(prompt).strip()
      if func_validate is None or func_validate(curr_gpt_response, prompt=prompt):
        return curr_gpt_response if func_clean_up is None else func_clean_up(curr_gpt_response, prompt=prompt)
      if verbose:
        print(f"---- repeat count: {i}")
        print(curr_gpt_response)
        print("~~~~")
    except Exception:
      pass
  print("FAIL SAFE TRIGGERED")
  return fail_safe_response


# ============================================================================
# ###################[SECTION 2: ORIGINAL GPT-3 STRUCTURE] ###################
# ============================================================================

def GPT_request(prompt: str, gpt_parameter: Dict[str, Any]) -> str:
  """
  Backward compatible wrapper. If a legacy completion model is passed in
  gpt_parameter['engine'], this function routes to a chat model with similar
  parameters. The prompt is placed in a single user message.
  Supported params in gpt_parameter:
    engine, temperature, max_tokens, top_p, frequency_penalty, presence_penalty, stream, stop
  """
  temp_sleep()

  # Map legacy engines to current chat models
  engine = gpt_parameter.get("engine", "")
  model = DEFAULT_CHAT_MODEL
  if isinstance(engine, str) and engine.strip():
    # If a valid chat model is provided, use it
    model = engine

  try:
    completion = _chat_create(
      model=model,
      messages=[{"role": "user", "content": prompt}],
      temperature=gpt_parameter.get("temperature", 0),
      max_tokens=gpt_parameter.get("max_tokens", 256),
      top_p=gpt_parameter.get("top_p", 1),
      frequency_penalty=gpt_parameter.get("frequency_penalty", 0),
      presence_penalty=gpt_parameter.get("presence_penalty", 0),
      stop=gpt_parameter.get("stop"),
      stream=False,  # keep non streaming to preserve old behavior
    )
    return _first_choice_text_from_chat(completion)
  except openai.APIError as e:
    print("API ERROR", repr(e))
    return "TOKEN LIMIT EXCEEDED"
  except Exception as e:
    print("UNEXPECTED ERROR", repr(e))
    return "TOKEN LIMIT EXCEEDED"


def generate_prompt(curr_input: Any, prompt_lib_file: str) -> str:
  """
  Takes in the current input and a path to a prompt file. The prompt file
  contains placeholders !<INPUT {i}>! that will be replaced.
  """
  if isinstance(curr_input, str):
    curr_input = [curr_input]
  curr_input = [str(i) for i in curr_input]

  with open(prompt_lib_file, "r", encoding="utf-8") as f:
    prompt = f.read()
  for count, i in enumerate(curr_input):
    prompt = prompt.replace(f"!<INPUT {count}>!", i)
  if "<commentblockmarker>###</commentblockmarker>" in prompt:
    prompt = prompt.split("<commentblockmarker>###</commentblockmarker>")[1]
  return prompt.strip()


def safe_generate_response(
  prompt: str,
  gpt_parameter: Dict[str, Any],
  repeat: int = 5,
  fail_safe_response: str = "error",
  func_validate: Optional[Callable[..., bool]] = None,
  func_clean_up: Optional[Callable[..., str]] = None,
  verbose: bool = False,
) -> str:
  if verbose:
    print(prompt)

  for i in range(repeat):
    curr_gpt_response = GPT_request(prompt, gpt_parameter)
    if func_validate is None or func_validate(curr_gpt_response, prompt=prompt):
      return curr_gpt_response if func_clean_up is None else func_clean_up(curr_gpt_response, prompt=prompt)
    if verbose:
      print("---- repeat count:", i, curr_gpt_response)
      print("~~~~")
  return fail_safe_response


# ============================================================================
# #####################[SECTION 3: STRUCTURED OUTPUTS] #######################
# ============================================================================

def structured_output_request(
  prompt: str,
  response_model: Type[T],
  model: str = DEFAULT_CHAT_MODEL,
  temperature: float = 0,
  max_tokens: int = 1000,
) -> Optional[T]:
  """
  Make a structured output request using Pydantic models.

  Args:
    prompt: The prompt to send to the model
    response_model: Pydantic model class defining the expected structure
    model: Model to use (defaults to DEFAULT_CHAT_MODEL)
    temperature: Temperature for generation
    max_tokens: Maximum tokens to generate

  Returns:
    Instance of response_model with the structured data, or None if error
  """
  temp_sleep()

  try:
    completion = client.beta.chat.completions.parse(
      model=model,
      messages=[{"role": "user", "content": prompt}],
      response_format=response_model,
      temperature=temperature,
      max_tokens=max_tokens,
    )
    return completion.choices[0].message.parsed
  except Exception as e:
    print(f"Structured output error: {repr(e)}")
    return None


def safe_structured_output(
  prompt: str,
  response_model: Type[T],
  gpt_parameter: Optional[Dict[str, Any]] = None,
  repeat: int = 3,
  fail_safe_response: Optional[T] = None,
  verbose: bool = False,
) -> Optional[T]:
  """
  Safely generate a structured output with retries.

  Args:
    prompt: The prompt to send
    response_model: Pydantic model defining expected structure
    gpt_parameter: Optional dict with 'engine', 'temperature', 'max_tokens'
    repeat: Number of retry attempts
    fail_safe_response: Default response if all attempts fail
    verbose: Whether to print debug info

  Returns:
    Parsed instance of response_model or fail_safe_response
  """
  if gpt_parameter is None:
    gpt_parameter = {}

  model = gpt_parameter.get("engine", DEFAULT_CHAT_MODEL)
  temperature = gpt_parameter.get("temperature", 0)
  max_tokens = gpt_parameter.get("max_tokens", 1000)

  if verbose:
    print("STRUCTURED OUTPUT PROMPT")
    print(prompt)
    print(f"Model: {response_model.__name__}")

  for i in range(repeat):
    try:
      result = structured_output_request(
        prompt,
        response_model,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
      )
      if result is not None:
        if verbose:
          print(f"Success on attempt {i+1}")
        return result
      if verbose:
        print(f"---- retry {i+1}: received None")
    except Exception as e:
      if verbose:
        print(f"---- retry {i+1}: {repr(e)}")
      continue

  if verbose:
    print("FAIL SAFE TRIGGERED")
  return fail_safe_response


def get_embedding(text: str, model: str = DEFAULT_EMBEDDING_MODEL):
  """
  Return a single embedding vector. Uses text-embedding-3-small by default.
  """
  text = (text or "").replace("\n", " ")
  if not text:
    text = "this is blank"
  return client.embeddings.create(input=[text], model=model).data[0].embedding


if __name__ == '__main__':
  gpt_parameter = {
    "engine": DEFAULT_CHAT_MODEL,
    "max_tokens": 50,
    "temperature": 0,
    "top_p": 1,
    "stream": False,
    "frequency_penalty": 0,
    "presence_penalty": 0,
    "stop": ['"'],
  }
  curr_input = ["driving to a friend's house"]
  prompt_lib_file = "prompt_template/test_prompt_July5.txt"
  prompt = generate_prompt(curr_input, prompt_lib_file)

  def __func_validate(gpt_response, **kwargs):
    if len(gpt_response.strip()) <= 1:
      return False
    if len(gpt_response.strip().split(" ")) > 1:
      return False
    return True

  def __func_clean_up(gpt_response, **kwargs):
    cleaned_response = gpt_response.strip()
    return cleaned_response

  output = safe_generate_response(
    prompt,
    gpt_parameter,
    5,
    "rest",
    __func_validate,
    __func_clean_up,
    True,
  )

  print(output)
