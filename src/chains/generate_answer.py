from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.runnables import RunnableSequence


def create_generate_chain(google_api_key: str = None, model_name: str = None) -> RunnableSequence:
    """Creates a chain to generate answers based on context and question."""
    from ..config import get_llm_model
    import os
    openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
    
    # Use explicitly passed model_name if available, else fallback to config or default
    final_model = model_name if model_name else get_llm_model()
    
    if openrouter_api_key:
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=openrouter_api_key,
            model=final_model if "free" in final_model or "/" in final_model else f"google/{final_model}",
            temperature=0,
            max_tokens=None,
            timeout=None,
            max_retries=2,
        )
    else:
        from langchain_google_genai import ChatGoogleGenerativeAI
        llm = ChatGoogleGenerativeAI(
            model=get_llm_model(),
            google_api_key=google_api_key,
            temperature=0,
            max_tokens=None,
            timeout=None,
            max_retries=2,
        )

    prompt = ChatPromptTemplate.from_template(
        """Context:
        {context}

        Question: {question}

        You are an assistant tasked with answering questions accurately, using only the information provided internally. If the necessary information is not available, simply respond that you do not know the answer, without referring to any source or context.
    
        Answer:
        """
    )

    return prompt | llm | StrOutputParser()