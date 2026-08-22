from unittest.mock import MagicMock, patch
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

def test_generate_payload_stream_false():
    """Verify that _generate passes stream=False to _get_request_payload.
    
    This ensures that even if the model is configured for streaming, 
    the internal request payload for non-streaming calls explicitly 
    sets stream=False to avoid unexpected streaming behavior from the API.
    """
    chat = ChatOpenAI(api_key="test", streaming=True)
    
    # Mock _ensure_sync_client_available to avoid real client initialization
    chat._ensure_sync_client_available = MagicMock()
    # Mock client and its completions.create method
    chat.client = MagicMock()
    
    with patch.object(ChatOpenAI, "_get_request_payload", wraps=chat._get_request_payload) as mock_payload:
        try:
            chat._generate([HumanMessage(content="hello")])
        except Exception:
            # We don't care about the actual call failure, only the payload generation
            pass
        
        # Verify that stream=False was passed to _get_request_payload
        assert mock_payload.call_args is not None
        assert mock_payload.call_args.kwargs.get("stream") is False

async def test_agenerate_payload_stream_false():
    """Verify that _agenerate passes stream=False to _get_request_payload."""
    chat = ChatOpenAI(api_key="test", streaming=True)
    
    # Mock client and its completions.create method
    chat.async_client = MagicMock()
    
    with patch.object(ChatOpenAI, "_get_request_payload", wraps=chat._get_request_payload) as mock_payload:
        try:
            await chat._agenerate([HumanMessage(content="hello")])
        except Exception:
            pass
        
        assert mock_payload.call_args is not None
        assert mock_payload.call_args.kwargs.get("stream") is False

if __name__ == "__main__":
    import asyncio
    test_generate_payload_stream_false()
    asyncio.run(test_agenerate_payload_stream_false())
    print("Tests PASSED")
