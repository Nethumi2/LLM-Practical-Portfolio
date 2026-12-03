# Final Reflection

## 1. Introduction

Over the course of six labs, I moved from classical machine learning to building modern LLM-powered systems. Each lab built on the one before it, starting with simple text classification and ending with AI agents that can reason and use tools. This reflection covers what I learned, the challenges I faced, and how my understanding of AI has changed.

## 2. My Learning Journey

**Lab 01: Machine Learning (Sentiment Analysis)**
I began with the fundamentals of the machine learning workflow: cleaning and preparing text data, training a classifier, and evaluating its performance. This lab showed me that the quality of the data and the way it is prepared often matter as much as the model itself.

**Lab 02: LLMs in Everyday Life**
In this lab I explored how large language models can be used for everyday tasks. I saw how useful they are, but also noticed their weaknesses, such as inconsistent answers, confident mistakes, and sensitivity to how a prompt is worded. It taught me that good prompt design is a real skill.

**Lab 03: Tiny Transformer**
Building a small transformer made ideas like self-attention, embeddings, and positional encoding concrete instead of abstract. Seeing how the pieces fit together helped me understand why transformers became the foundation of modern language models.

**Lab 04: Fine-Tuning an LLM**
I learned how to adapt a pre-trained model to a specific task rather than training one from scratch. This lab showed me the importance of good training data, careful choice of settings, and the practical limits of available computing resources.

**Lab 05: RAG Pipeline**
I built a retrieval-augmented generation system that gives a model access to external documents. This showed me how grounding answers in real data can reduce hallucinations, and how choices like document chunking and retrieval quality directly affect the final answer.

**Lab 06: AI Agents**
In the final lab, I worked with agents that can plan, make decisions, and call tools to complete multi-step tasks. This showed me that LLMs can do much more than generate text, and also how difficult it is to make such systems reliable and predictable.

## 3. Key Skills Gained

- Using Python for machine learning and NLP workflows
- Working with pre-trained models and related libraries
- Training, fine-tuning, and evaluating models
- Designing RAG pipelines and AI agents
- Writing prompts that produce more reliable results
- Documenting technical work clearly and managing it with Git and GitHub

## 4. Challenges and How I Overcame Them

| Challenge | How I Overcame It |
|-----------|-------------------|
| Limited computing resources when working with larger models | Used smaller models and efficient approaches, and ran experiments on cloud notebooks |
| Understanding the internal workings of the transformer | Broke the architecture into small parts and tested each one separately |
| Inconsistent or irrelevant answers in the RAG pipeline | Adjusted how documents were split and retrieved, then tested again |
| Unpredictable behavior in agents | Refined prompts and added clearer instructions and constraints |
| Debugging errors across different libraries and versions | Read documentation carefully and tested changes step by step |

## 5. Ethical Considerations and Limitations

Working with LLMs made me more aware of their limits and risks:

- **Hallucinations:** Models can produce convincing but incorrect information, so outputs should always be checked.
- **Bias:** Models can reflect biases present in their training data.
- **Privacy:** Using personal or sensitive documents in systems like RAG requires care.
- **Safety of agents:** Agents that can take actions need safeguards so they do not cause unintended results.
- **Responsible use:** AI should support human judgment, not replace it.

## 6. What I Would Do Differently

If I repeated these labs, I would:

- Evaluate my models more rigorously, using clearer metrics and more test cases
- Experiment with a wider range of models and compare them
- Keep more detailed notes on each experiment so results are easier to reproduce
- Turn one of the projects into a simple web application
- Explore more advanced agent designs

## 7. Conclusion

This portfolio showed me that building with LLMs is about more than the models themselves. Data quality, evaluation, system design, and responsible use all play an important role. Going from a basic sentiment classifier to a working agent gave me a clear picture of how modern AI systems are built, and I feel much more confident taking on new projects in this field.
