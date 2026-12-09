import _bootstrap
import importlib.util,json,platform
print(json.dumps(dict(python=platform.python_version(),numpy_available=importlib.util.find_spec('numpy') is not None,torch_available=importlib.util.find_spec('torch') is not None,transformers_available=importlib.util.find_spec('transformers') is not None,base_models_downloaded_by_this_command=False),indent=2))
