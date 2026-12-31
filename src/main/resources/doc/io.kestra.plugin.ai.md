# How to use the Kestra AI plugin

Run AI completions, structured extraction, image generation, RAG pipelines, and autonomous agents from Kestra flows.

## Authentication

All tasks require a `provider` object that selects the LLM backend and carries its credentials. Set `modelName` on each concrete provider (or each nested provider when using `Fallback`). Available providers: `OpenAI`, `Anthropic`, `GoogleGemini`, `GoogleVertexAI`, `AzureOpenAI`, `Ollama`, `MistralAI`, `AmazonBedrock`, `GitHubModels`, `HuggingFace`, `LocalAI`, `OciGenAI`, `OpenRouter`, `DeepSeek`, `XAI`, `HuaweiMaaS`, `Cohere`, `Fallback`, `DashScope`, `WatsonxAI`, `WorkersAI`, `ZhiPuAI`, `DockerModel`, `Langdock`, `Onnx`, and `OpenAICompliantProvider` for any OpenAI-compatible endpoint.

`HuaweiMaaS` connects to Huawei Cloud ModelArts Studio through its OpenAI-compatible chat API. Set `apiKey` and `modelName`, and optionally override `baseUrl`. The default endpoint is `https://api-ap-southeast-1.modelarts-maas.com/openai/v1`. This API is currently supported only in the CN-Hong Kong region, and API keys must match the region and endpoint. Image generation and embeddings are not supported by this provider implementation.

`XAI` connects to xAI's OpenAI-compatible API. Set `apiKey` and `modelName` (for example, `grok-3` for chat completion), and optionally override `baseUrl` (default: `https://api.x.ai/v1`). Chat completion and image generation are supported; embeddings are not supported. For image generation, configure an xAI image model ID (for example, `grok-2-image`) instead of a chat model.

`Langdock` reaches OpenAI/Azure OpenAI-backed models via `modelFamily: OPENAI` (default) or Claude models via `modelFamily: ANTHROPIC` — set `apiKey`, `modelFamily`, and `region` (`EU` default or `US`). Embeddings always use the OpenAI route (use a workspace key with the Embedding API scope if your key is refused); image generation is unsupported. Use `langdock.ListModels` to discover valid `modelName` values for a given family.

`Onnx` computes embeddings in-process on CPU, with no API key or model server — set `modelUri` and `tokenizerUri` to the `.onnx` model and its Hugging Face `tokenizer.json` (`nsfile://`, `kestra://`, or allowed `file://` URIs), and `poolingMode` (`MEAN` default, `CLS` for BGE models). It supports BERT-style sentence-embedding models only; chat and image generation are unsupported. Each worker keeps at most 2 models loaded between embedding calls, unloads the least recently used one when another is needed, and unloads a model after about 10 minutes without use; administrators can change the limit with the `max-loaded-models` plugin configuration of `io.kestra.plugin.ai.provider.Onnx`, and should set it to at least the number of distinct models used at the same time.

Most providers set `apiKey` (required for their respective service). `AzureOpenAI` uses `endpoint` plus `apiKey` or OAuth credentials. `Ollama` uses `endpoint` (e.g. `http://localhost:11434`). `GoogleVertexAI` uses `projectId` and `location`, and authenticates like the GCP plugin: `serviceAccount` (JSON key) or Application Default Credentials, with optional `impersonatedServiceAccount` and `scopes`.

Store secrets in [secrets](https://kestra.io/docs/concepts/secret) and set connection properties on each task.

### Proxy

Set `proxy` (`type`, `address`, `port`, and optionally `username` and `password`) on a provider, or on the Chroma and Elasticsearch embedding stores, the Tavily and Firecrawl web searches, and `langdock.ListModels`, to route its requests through a proxy. `type` defaults to `DIRECT`, which means no proxy: set it to `HTTP`. Basic proxy authentication works for HTTP proxies, also for HTTPS targets. Store the password as a secret.

`SOCKS` is accepted only without credentials, and not at all by `AmazonBedrock`, `GoogleVertexAI`, `OciGenAI`, `WatsonxAI` and the Elasticsearch store, which take HTTP proxies only. `WatsonxAI` also rejects `username` and `password`: use an HTTP proxy without credentials.

Token and credential calls use the proxy too (Azure, watsonx.ai, and Vertex AI with a service account, user or impersonated credentials). Vertex AI Compute Engine credentials call the metadata server directly, and any other Vertex AI credential type fails the task when `proxy` is set.

A task fails instead of connecting directly when `proxy` is set on a client that cannot honor it: `LocalAI` embeddings, `ZhiPuAI`, `DashScope`, the `GoogleVertexAI` image model, `Onnx`, and a `Fallback` itself (set `proxy` on each wrapped provider instead). Google Custom Search and the MCP clients have no `proxy` property, so setting one fails flow validation.

### Ordered provider fallback

Use `Fallback` to try chat providers in declaration order. It can advance to the next provider after connection failures, timeouts, or retriable provider errors such as HTTP 5xx and 429. Each nested provider receives the full configured timeout independently, so cumulative duration can approach N times that timeout, plus overhead, if multiple providers time out. This is not guaranteed because providers differ in how they apply timeouts. It does not fall back after authentication or invalid-request errors, guardrail violations, tool execution errors, or JSON/response-processing failures. The outer `Fallback` has no `modelName`; configure one on each nested provider. Fallback supports chat only; image and embedding operations are unsupported.

## Common properties

All tasks that generate text accept a `configuration` object (`ChatConfiguration`) to tune the model: set `temperature`, `topK`, `topP`, `seed`, `maxToken`, `logRequests`, `logResponses`. Enable extended thinking with `thinkingEnabled`, `thinkingBudgetTokens`, and `returnThinking`. Control response format with `configuration.responseFormat` — set `type` to `TEXT` (default) or `JSON`; for JSON output also set `jsonSchema` and optionally `strictJson`.

## Tasks

### Completions

`completion.ChatCompletion` sends a multi-turn conversation to the model — set `messages` (required, list of objects with `type` (`SYSTEM`, `USER`, or `AI`) and `content`) and `provider`. Optionally pass `configuration` and `tools` (list of tool providers). The output includes `textOutput`, `jsonOutput`, `tokenUsage`, `finishReason`, `toolExecutions`, `thinking`, and `sources`.

`completion.Classification` classifies text — set `prompt` (required), `classes` (required, list of label strings), and `provider`. Optionally override `systemMessage` and pass `configuration`. The output includes `classification`, `tokenUsage`, and `finishReason`.

`completion.ImageGeneration` generates an image from a text description — set `prompt` (required) and `provider`. The output includes `imageUrl`, `tokenUsage`, and `finishReason`.

`completion.JSONStructuredExtraction` extracts structured data from text — set `schemaName` (required), `jsonFields` (required, list of field names to extract), and `provider`. Optionally set `prompt`, `systemMessage`, and `configuration`. The output includes `schemaName`, `extractedJson`, `tokenUsage`, and `finishReason`.

### RAG

`rag.IngestDocument` ingests documents into an embedding store — set `provider` (embedding model, required) and `embeddings` (store, required). Provide content via one or more of: `fromPath` (path in task working directory), `fromInternalURIs` (list of `kestra://` URIs), `fromExternalURLs` (list of HTTP URLs), or `fromDocuments` (inline list with `content` and optional `metadata`). Control chunking with `documentSplitter` (set `splitter` type: `RECURSIVE`, `PARAGRAPH`, `LINE`, `SENTENCE`, or `WORD`; plus `maxSegmentSizeInChars` and `maxOverlapSizeInChars`). Attach a top-level `metadata` map to tag every ingested document whatever its source — existing keys always win on collision, so an inline document's own `metadata` and loader-injected keys (`file_name`, `absolute_directory_path`, `url`) are never overwritten (supported value types: String, UUID, Integer, Long, Float, Double). Set `drop: true` to clear the store before ingesting. Set `bulkSize` to control batch size (default 500). The output includes `ingestedDocuments`, `inputTokenCount`, `outputTokenCount`, and `totalTokenCount`.

`rag.Search` retrieves matching chunks from an embedding store — set `query` (required), `maxResults` (required), `minScore` (required), `provider` (required), and `embeddings` (required). Set `fetchType` to control output (default `NONE`; use `FETCH`, `FETCH_ONE`, or `STORE` to surface results). The output includes `results`, `uri`, and `size`.

`rag.ChatCompletion` runs a retrieval-augmented chat — set `prompt` (required) and `chatProvider` (required, the LLM). Configure retrieval via `embeddings` and `embeddingProvider`, or provide `contentRetrievers` (a list of `EmbeddingStoreRetriever`, `FirecrawlWebSearch`, `SearchApiWebSearch`, or `TavilyWebSearch` retriever objects). Control retrieval with `contentRetrieverConfiguration` (defaults: `maxResults` 3, `minScore` 0.0). Optionally set `systemMessage`, `tools`, `memory`, and `chatConfiguration`.

### Agent

`agent.AIAgent` runs an autonomous agent loop — set `prompt` (required) and `provider` (required). Attach callable tools via `tools` (list of tool providers). Optionally set `systemMessage`, `configuration`, `memory`, `contentRetrievers`, `maxSequentialToolsInvocations`, `outputFiles`, `guardrails` (input/output rules evaluated before/after the model call), and `observability` (LangfuseObservability for tracing).

`agent.A2AClient` proxies a prompt to a remote agent over the A2A (Agent-to-Agent) protocol — set `serverUrl` (required) and `prompt` (required). The output includes `textOutput`.

### Direct MCP calls

Unlike the `SseMcpClient` / `StreamableHttpMcpClient` tool providers below (which expose an MCP server's tools to an agent, letting the LLM decide when to call them), `mcp.ListTools` and `mcp.CallTool` connect to an MCP server directly from a flow — no LLM involved.

`mcp.ListTools` returns the tool catalogue of an MCP server — set `url` (required). The output includes `tools` (name, description, and argument JSON schema for each tool).

`mcp.CallTool` invokes a single tool on an MCP server — set `url` (required), `tool` (required), and `arguments`. Set `failOnToolError` (default `true`) to control whether an MCP-reported tool error fails the task or is instead surfaced via `isError`/`errorMessage`. The output includes `result`, `structuredContent`, `isError`, and `errorMessage`.

### Langdock

`langdock.ListModels` lists the model IDs available on a Langdock Completion API route — set `apiKey` (required). Optionally set `modelFamily` (default `OPENAI`), `region` (default `EU`), and `baseUrl` (dedicated deployments). The output includes `models` (each with `id`, and optionally `displayName`, `createdAt`, `ownedBy`) and `count`.

## Embedding stores

Configure `embeddings` with one of these subtypes:

- **KestraKVStore** — uses Kestra's built-in KV store; optionally set `kvName` (default `{{ flow.id }}-embedding-store`)
- **Pinecone** — set `apiKey`, `cloud`, `region`, and `index` (all required); optionally `namespace`
- **Qdrant** — set `apiKey`, `host`, `port`, and `collectionName` (all required)
- **Redis** — set `host` and `port` (both required); optionally set `indexName` (default `embedding-index`)
- **PGVector** — set `host`, `port`, `user`, `password`, `database`, and `table` (all required); optionally `useIndex` (default false)
- **MongoDBAtlas** — set `scheme` (e.g. `mongodb+srv`), `host`, `database`, `collectionName`, and `indexName` (all required); authenticate with `username` and `password`
- **Chroma** — connect to a Chroma vector database
- **Weaviate** — connect to a Weaviate instance
- **MariaDB** — use MariaDB as a vector store
- **Milvus** — connect to a Milvus cluster
- **Elasticsearch** — connect to an Elasticsearch index
- **Tablestore** — connect to Alibaba Cloud Tablestore

## Memory providers

Configure `memory` on chat and agent tasks with one of these subtypes:

- **KestraKVStore** — persists memory in Kestra's KV store
- **Redis** — set `host` (required) and `port` (default 6379)
- **PostgreSQL** — set `host`, `database`, `user`, and `password` (all required); optionally `port` (default 5432) and `tableName` (default `chat_memory`)

All memory providers share `messages` (default 10), `ttl` (default PT1H), `memoryId` (default `{{labels.system.correlationId}}`), and `drop` (default `NEVER`; also `BEFORE_TASKRUN` or `AFTER_TASKRUN`).

## Tools

Configure `tools` on chat and agent tasks with one of these subtypes:

- **TavilyWebSearch** — set `apiKey` (required)
- **CodeExecution** — set `apiKey` (required, RapidAPI key for Judge0)
- **Script**: lets the agent write and run scripts. An agent can only have one. Each language (Python, Node.js, Shell, R, Go, Ruby, PowerShell) needs its script plugin. Optionally set `languages`, `containerImage` (single language only), `taskRunner` (default Docker, which needs a Docker daemon on the worker), and `timeout` (default PT10M per script). With the Kubernetes task runner, set `syncWorkingDirectory: true` to get created files back
- **FirecrawlWebSearch** — set `apiKey` (required); optionally set `scrapeContent: true` to return each result page as Markdown
- **GoogleCustomWebSearch** — set `apiKey` and `csi` (Custom Search Engine ID, both required)
- **SearchApiWebSearch** — set `apiKey` (required); optionally set `engine` (default `GOOGLE`; also `GOOGLE_NEWS`, `BING`, `BING_NEWS`, `BAIDU`) and `parameters` (engine-specific query parameters such as `hl` and `gl`). The retriever version also accepts `maxResults` (default 3, between 1 and 10)
- **KestraFlow** / **KestraTask** — invoke other Kestra flows or tasks as tools. For `KestraFlow`, optional `allowedFlows` restricts execution to exact `namespace` and `flowId` pairs; all other selections, including cross-pair combinations, are rejected. This also applies to predefined flows. Omitting `allowedFlows` keeps execution unrestricted.
- **AIAgent** — call a nested AI agent as a tool (sub-agent delegation); set `name`, `description`, and `provider`
- **Skill** — provide reusable skills (instructions and resources) to an agent
- **SseMcpClient** / **StdioMcpClient** / **StreamableHttpMcpClient** / **DockerMcpClient** — connect to MCP servers
- **A2AClient** — connect to an A2A-compatible agent
