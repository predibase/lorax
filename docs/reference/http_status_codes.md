# HTTP Status Codes

When interacting with the LoRAX API, you may encounter the following HTTP status codes. This page explains what each code means and how to handle it.

## Success

| Code | Name | Description |
|------|------|-------------|
| 200 | OK | The request completed successfully. The response body contains the generated text. |

## Client Errors

| Code | Name | Description |
|------|------|-------------|
| 400 | Bad Request | The request was malformed or missing required fields. Check that your request body is valid JSON and all required parameters are present. |
| 404 | Not Found | The requested endpoint or adapter does not exist. Verify the URL and adapter ID. |
| 413 | Payload Too Large | The input exceeds the maximum allowed token length configured for the server (`--max-input-length`). Reduce the length of your input. |
| 422 | Unprocessable Entity | The request parameters failed validation. Check the error message for details on which parameter is invalid. |
| 429 | Too Many Requests | The server is overloaded and cannot accept new requests at this time. Implement exponential backoff and retry the request. |

## Server Errors

| Code | Name | Description |
|------|------|-------------|
| 424 | Failed Dependency | A downstream dependency failed during the request. This is commonly seen when adapter loading fails, the model encounters a generation error, or a CUDA error occurs during inference. Check server logs for more detail. |
| 500 | Internal Server Error | An unexpected error occurred on the server. Check the server logs for more information. |
| 503 | Service Unavailable | The server is not yet ready to handle requests (e.g. still loading the model). Wait and retry after a short delay. |

## Common Scenarios

**Why am I seeing 424?**

A `424 Failed Dependency` is one of the most common errors in LoRAX. It typically means:
- The adapter ID you provided could not be found or loaded from the specified source (HuggingFace Hub, S3, Predibase, etc.)
- The model encountered an error during token generation (e.g. a CUDA out-of-memory error)
- The input triggered an unexpected runtime exception in the server

Check the LoRAX server logs for a more detailed error message.

**Why am I seeing 422?**

A `422 Unprocessable Entity` means your request parameters are invalid. Common causes:
- `max_new_tokens` exceeds the server's configured limit
- Invalid values for sampling parameters like `temperature`, `top_p`, or `top_k`
- Unsupported `response_format` value

**Why am I seeing 413?**

Your input is too long. Either reduce the input size or restart the server with a higher `--max-input-length` value.
