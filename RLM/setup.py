from setuptools import setup, find_packages

setup(
    name="rlm",
    version="0.1.0",
    description="Recursive Language Models - CMU 11-868 LLM Systems Project",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24.0",
    ],
    extras_require={
        "openai": ["openai>=1.0.0"],
        "huggingface": ["transformers>=4.35.0", "torch>=2.0.0"],
        "all": ["openai>=1.0.0", "transformers>=4.35.0", "torch>=2.0.0", "tiktoken>=0.5.0"],
    },
)
