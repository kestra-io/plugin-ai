# Provider Configuration Audit

This audit tracks whether each chat provider forwards the common
`ChatConfiguration` settings to its underlying model builder.

## Status legend

- **Forwarded**: Confirmed in provider implementation.
- **Rejected**: Provider explicitly rejects the setting.
- **Not forwarded**: The inspected implementation does not pass it.
- **N/A**: Not applicable to that provider.

## Common configuration settings

| Setting | Configuration property |
|---|---|
| Temperature | `temperature` |
| Top P | `topP` |
| Top K | `topK` |
| Seed | `seed` |
| Maximum tokens | `maxToken` |
| Request logging | `logRequests` |
| Response logging | `logResponses` |
| Thinking enabled | `thinkingEnabled` |
| Thinking budget | `thinkingBudgetTokens` |
| Return thinking | `returnThinking` |

## Provider audit

| Provider | Temperature | Top P | Top K | Seed | Max tokens | Request logging | Response logging | Thinking enabled | Thinking budget | Return thinking |
|---|---|---|---|---|---|---|---|---|---|---|
| AmazonBedrock | Forwarded | Forwarded | Forwarded | Rejected | Forwarded | Forwarded | Forwarded | Not forwarded | Forwarded | Forwarded |
| Anthropic | Forwarded | Forwarded | Forwarded | Rejected | Forwarded | Forwarded | Forwarded | Forwarded | Forwarded | Forwarded |
| AzureOpenAI | Forwarded | Forwarded | Rejected | Forwarded | Forwarded | Forwarded | Forwarded | Not forwarded | Not forwarded | Not forwarded |
| Cohere | Forwarded (base) | Forwarded (base) | Rejected (base) | Forwarded (base) | Forwarded (base) | Forwarded (base) | Forwarded (base) | Not forwarded (base) | Not forwarded (base) | Forwarded (base) |
| DashScope | Forwarded | Forwarded | Forwarded | Forwarded | Forwarded | Rejected | Rejected | Not forwarded | Not forwarded | Not forwarded |
| DeepSeek | Forwarded (base) | Forwarded (base) | Rejected (base) | Forwarded (base) | Forwarded (base) | Forwarded (base) | Forwarded (base) | Not forwarded (base) | Not forwarded (base) | Forwarded (base) |
| DockerModel | Forwarded (base) | Forwarded (base) | Rejected (base) | Forwarded (base) | Forwarded (base) | Forwarded (base) | Forwarded (base) | Not forwarded (base) | Not forwarded (base) | Forwarded (base) |
| GitHubModels | Forwarded | Forwarded | Not forwarded | Forwarded | Forwarded | Forwarded | Forwarded | Not forwarded | Not forwarded | Forwarded |
| GoogleGemini | Forwarded | Forwarded | Forwarded | Forwarded | Forwarded | Forwarded | Forwarded | Forwarded | Forwarded | Forwarded |
| GoogleVertexAI | Forwarded | Forwarded | Forwarded | Forwarded | Forwarded | Forwarded | Forwarded | Forwarded | Forwarded | Forwarded |
| HuaweiMaaS | Forwarded (base) | Forwarded (base) | Rejected (base) | Forwarded (base) | Forwarded (base) | Forwarded (base) | Forwarded (base) | Not forwarded (base) | Not forwarded (base) | Forwarded (base) |
| HuggingFace | Forwarded (base) | Forwarded (base) | Rejected (base) | Forwarded (base) | Forwarded (base) | Forwarded (base) | Forwarded (base) | Not forwarded (base) | Not forwarded (base) | Forwarded (base) |
| Langdock (OPENAI route) | Forwarded | Forwarded | Rejected | Forwarded | Forwarded | Forwarded | Forwarded | Not forwarded | Not forwarded | Forwarded |
| Langdock (ANTHROPIC route) | Forwarded | Forwarded | Forwarded | Rejected | Forwarded | Forwarded | Forwarded | Forwarded | Forwarded | Forwarded |
| LocalAI | Forwarded | Forwarded | Not forwarded | Not forwarded | Forwarded | Forwarded | Forwarded | Not forwarded | Not forwarded | Not forwarded |
| MistralAI | Forwarded | Forwarded | Rejected | Forwarded | Forwarded | Forwarded | Forwarded | Not forwarded | Not forwarded | Forwarded |
| OciGenAI | Forwarded | Forwarded | Forwarded | Forwarded | Forwarded | Not forwarded | Not forwarded | Not forwarded | Not forwarded | Not forwarded |
| Ollama | Forwarded | Forwarded | Forwarded | Forwarded | Forwarded | Forwarded | Forwarded | Forwarded | Not forwarded | Forwarded |
| OpenAI | Forwarded (base) | Forwarded (base) | Rejected (base) | Forwarded (base) | Forwarded (base) | Forwarded (base) | Forwarded (base) | Not forwarded (base) | Not forwarded (base) | Forwarded (base) |
| OpenRouter | Forwarded | Forwarded | Not forwarded | Forwarded | Forwarded | Forwarded | Forwarded | Not forwarded | Not forwarded | Forwarded |
| WatsonxAI | Forwarded | Forwarded | Not forwarded | Forwarded | Forwarded | Forwarded | Forwarded | Not forwarded | Not forwarded | Not forwarded |
| WorkersAI | Not forwarded | Not forwarded | Not forwarded | Not forwarded | Not forwarded | Not forwarded | Not forwarded | Not forwarded | Not forwarded | Not forwarded |
| XAI | Forwarded (base) | Forwarded (base) | Rejected (base) | Forwarded (base) | Forwarded (base) | Forwarded (base) | Forwarded (base) | Not forwarded (base) | Not forwarded (base) | Forwarded (base) |
| ZhiPuAI | Forwarded | Forwarded | Rejected | Rejected | Forwarded | Forwarded | Forwarded | Not forwarded | Not forwarded | Not forwarded |

`Onnx` is not listed in the matrix because it is an embedding-only provider
with no chat configuration to forward.

**Important:** "Not forwarded (base)" means the shared `OpenAICompliantProvider`
builder does not pass the setting. It does not establish that the vendor API
itself lacks support.

## Shared implementation findings

`OpenAICompliantProvider` forwards:

- temperature
- topP
- seed
- logRequests
- logResponses
- returnThinking
- maxToken as `maxCompletionTokens`

It explicitly rejects topK.

The following providers inherit this implementation:

- Cohere
- DeepSeek
- HuaweiMaaS
- HuggingFace
- OpenAI
- XAI

DockerModel overrides the method but delegates to the shared implementation.

Langdock delegates according to `modelFamily`:
- OPENAI uses `OpenAICompliantProvider` and inherits its forwarding behavior.
- ANTHROPIC uses `Anthropic` and inherits its forwarding behavior.

Both routes have separate credential-free WireMock contract tests:
- OPENAI route: `shouldForwardCommonConfigurationForLangdockOpenAiRoute`
- ANTHROPIC route: `shouldForwardCommonConfigurationForLangdockAnthropicRoute`

Anthropic forwards temperature, topK, topP, maxToken, request logging,
response logging, thinkingEnabled, thinkingBudgetTokens and returnThinking.
It explicitly rejects seed.

MistralAI forwards temperature, topP, seed, request logging, response
logging, returnThinking and maxToken. It explicitly rejects topK.
Thinking settings are not forwarded.

GoogleGemini forwards temperature, topK, topP, seed, request logging,
response logging, thinking configuration, returnThinking and maxToken.

AzureOpenAI forwards temperature, topP, seed, maxToken and combined request
and response logging. It explicitly rejects topK. The inspected builder does
not pass thinking settings.

LocalAI forwards temperature, topP, maxToken, request logging and response
logging. The inspected builder does not pass topK, seed or thinking settings.

OpenRouter forwards temperature, topP, seed, maxToken, request logging,
response logging and returnThinking. It extends `ModelProvider` directly, so it
does not reject topK: a configured topK is silently ignored. The inspected
builder does not pass thinking settings.


## Unsupported settings and implementation gaps

These statuses represent different situations and should not be treated
interchangeably.

### Explicitly rejected by provider implementation

| Provider | Setting | Evidence |
|---|---|---|
| Anthropic | Seed | Provider throws an `IllegalArgumentException` when seed is configured. |
| AzureOpenAI | Top K | Provider throws an `IllegalArgumentException` when topK is configured. |
| DashScope | Request logging, response logging | Provider explicitly throws an `IllegalArgumentException` when either setting is configured. |
| Langdock (OPENAI route) | Top K | Inherits the explicit topK rejection from OpenAICompliantProvider. |
| Langdock (ANTHROPIC route) | Seed | Inherits the explicit seed rejection from Anthropic. |
| MistralAI | Top K | Provider throws an `IllegalArgumentException` when topK is configured. |
| OpenAI-compatible providers | Top K | Shared `OpenAICompliantProvider` implementation rejects topK. |
| ZhiPuAI | Top K, seed | Provider explicitly throws an `IllegalArgumentException` when either setting is configured. |

### Not forwarded by inspected implementation

| Provider | Settings | Notes |
|---|---|---|
| AmazonBedrock | Thinking enabled | Reasoning is toggled only by the thinking budget (`enableReasoning(thinkingBudgetTokens)`); `thinkingEnabled` is never read. |
| AzureOpenAI | Thinking enabled, thinking budget, return thinking | Not passed by the inspected builder implementation. |
| DashScope | Thinking enabled, thinking budget, return thinking | Not passed by the inspected Qwen model builder. |
| GitHubModels | Top K, thinking enabled, thinking budget | Not passed by the inspected OpenAI chat builder. |
| Langdock (OPENAI route) | Thinking enabled, thinking budget | Not passed by OpenAICompliantProvider. |
| LocalAI | Top K, seed, thinking enabled, thinking budget, return thinking | Not passed by the inspected builder implementation. |
| MistralAI | Thinking enabled, thinking budget | Not passed by the inspected builder implementation. |
| OpenRouter | Top K, thinking enabled, thinking budget | Not passed by the inspected builder implementation. A configured topK is silently ignored rather than rejected. |
| OpenAI-compatible base providers | Thinking enabled, thinking budget | Not passed by the shared base implementation. |
| OciGenAI | Request logging, response logging, thinking enabled, thinking budget, return thinking | Neither OCI model builder passes these settings. |
| WatsonxAI | Top K, thinking enabled, thinking budget, return thinking | Not passed by the inspected WatsonxChatModel builder. |
| WorkersAI | Temperature, top P, top K, seed, max tokens, request logging, response logging, thinking enabled, thinking budget, return thinking | The inspected WorkersAiChatModel builder does not pass any common ChatConfiguration settings. |
| ZhiPuAI | Thinking enabled, thinking budget, return thinking | Not passed by the inspected ZhipuAiChatModel builder. |

Not forwarded does not automatically mean unsupported by the vendor API.
These cases should be evaluated separately before deciding whether a
provider-specific forwarding change is needed.

### Follow-up classification

- **Vendor unsupported:** The underlying API or SDK does not support the setting.
- **Implementation gap:** The underlying API supports the setting, but the provider does not forward it.
- **Explicit rejection:** The provider deliberately throws an exception instead of accepting the setting.
- **Unverified:** The provider implementation still needs inspection or a test.

## SDK and cloud-auth providers

These providers need separate builder-level verification where possible.
They should not be silently omitted from the audit merely because they do
not use the same HTTP-stub setup.

- AmazonBedrock
- GoogleVertexAI
- OciGenAI

## Contract test scope

The credential-free shared contract test currently covers:

| Provider | Coverage |
|---|---|
| OpenAI | Common configuration forwarding and topK rejection |
| Cohere | Common configuration forwarding and topK rejection |
| DeepSeek | Common configuration forwarding and topK rejection |
| HuaweiMaaS | Common configuration forwarding and topK rejection |
| HuggingFace | Common configuration forwarding and topK rejection |
| XAI | Common configuration forwarding and topK rejection |
| DockerModel | Common configuration forwarding and topK rejection |
| Langdock (OPENAI route) | Common configuration forwarding |
| Langdock (ANTHROPIC route) | Common configuration forwarding |

WireMock is used for local HTTP stubs. These tests require no external
network access or real provider credentials.

### Providers requiring separate verification

AmazonBedrock, GoogleVertexAI and OciGenAI use SDK or cloud-auth
integrations and are not covered by the shared HTTP contract test.

Their configuration forwarding should be verified through builder-level
assertions where feasible. Any settings that cannot be verified without
credentials or external services should be explicitly documented with
the reason.

### Remaining providers

The providers below accept a base URL (`endpoint` for AzureOpenAI and Ollama),
so they can be tested offline in principle. They are not covered by the shared
contract test yet, for the reasons listed. Their forwarding behavior is
recorded in the audit matrix above.

| Provider | Why it is not covered yet |
|---|---|
| GitHubModels | Uses the OpenAI wire format but extends `ModelProvider`, not `OpenAICompliantProvider`, so it does not fit the shared test's provider type. Silently ignores topK instead of rejecting it, so it needs its own expectation. |
| OpenRouter | Uses the OpenAI wire format but extends `ModelProvider`, not `OpenAICompliantProvider`. Silently ignores topK instead of rejecting it, so it needs its own expectation. |
| LocalAI | Uses the OpenAI wire format but extends `ModelProvider`. Does not forward topK or seed, so it needs its own expectations. |
| MistralAI | Uses the OpenAI wire format but extends `ModelProvider`. Rejects topK with its own message, so it needs its own expectation. |
| Anthropic | Uses the Anthropic messages format and path. Needs its own JSON stub, as the Langdock ANTHROPIC route test does. |
| GoogleGemini | Uses the Gemini request format and path. Needs its own JSON stub. |
| Ollama | Uses the Ollama chat format and path, configured through `endpoint`. Needs its own JSON stub. |
| AzureOpenAI | Uses a deployment-based URL and its own SDK client, configured through `endpoint`. Needs its own stub setup. |
| DashScope | Uses the DashScope Qwen SDK with its own request format. Needs its own stub setup. |
| ZhiPuAI | Uses the ZhiPu SDK with its own request format. Needs its own stub setup. |
| WatsonxAI | Uses the watsonx SDK, which also involves IAM token handling. Needs its own stub setup. |

Do not treat an untested provider as contract-tested merely because
its implementation inherits a shared base class.

## Follow-up work

1. Expand the shared parameterized JUnit contract test to cover the remaining eligible providers.
2. Document vendor-unsupported settings separately from implementation gaps.
3. Fix genuine forwarding gaps in separate provider-specific changes.
4. Keep this audit synchronized with the contract test.