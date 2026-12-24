import { fauxAssistantMessage, fauxToolCall, type ImageContent } from "@earendil-works/pi-ai";
import { afterEach, describe, expect, it } from "vitest";
import { createHarness, type Harness } from "../harness.ts";

const COPILOT_413 = 'github-copilot API error (413): {"message":"failed to parse request","code":""}';
const COPILOT_CHAT_413 = "413 Request Entity Too Large";
const COPILOT_408_BODY_TIMEOUT =
	'github-copilot API error (408): {"message":"Timed out reading request body. Try again, or use a smaller request size.","code":"user_request_timeout"}';
// OpenCode Go sends its 48 MiB body cap as HTTP 400 with a message that also looks like a transient upstream failure.
const OPENCODE_GO_400 =
	'400: {"param":null,"type":"invalid_request_error","code":"invalid_request_error","message":"Upstream request failed: [invalid_request_error] decoded body exceeds 50331648 bytes (request_id: gw-ede9672ddf8c-33635dd)"}';
const OPENCODE_GO_LIMIT = 50_331_648;
const RECENT_PROMPT = "Continue the task using the recent notes.";

function seedImageHistory(harness: Harness, imageData: string): void {
	const timestamp = Date.now() - 10_000;
	const model = harness.getModel();
	harness.sessionManager.appendMessage({ role: "user", content: "Review the old images", timestamp });
	harness.sessionManager.appendMessage({
		...fauxAssistantMessage(fauxToolCall("read", { path: "old-images" }, { id: "read-images" }), {
			stopReason: "toolUse",
			timestamp,
		}),
		provider: model.provider,
		api: model.api,
		model: model.id,
	});
	harness.sessionManager.appendMessage({
		role: "toolResult",
		toolCallId: "read-images",
		toolName: "read",
		content: Array.from(
			{ length: 140 },
			(): ImageContent => ({
				type: "image",
				mimeType: "image/png",
				data: imageData,
			}),
		),
		isError: false,
		timestamp,
	});
	harness.sessionManager.appendMessage({
		...fauxAssistantMessage("Finished reviewing the old images", { timestamp }),
		provider: model.provider,
		api: model.api,
		model: model.id,
	});
	// Keep a completed recent turn so recovery does not summarize the entire current
	// request when it omits the failed assistant attempt. The old images are outside
	// the default 20k-token retained tail.
	harness.sessionManager.appendMessage({
		role: "user",
		content: `Recent task notes: ${"x".repeat(80_000)}`,
		timestamp,
	});
	harness.sessionManager.appendMessage({
		...fauxAssistantMessage("Ready to continue", { timestamp }),
		provider: model.provider,
		api: model.api,
		model: model.id,
	});
	harness.session.agent.state.messages = harness.sessionManager.buildSessionContext().messages;
}

describe("Request-size overflow recovery", () => {
	const harnesses: Harness[] = [];

	afterEach(() => {
		while (harnesses.length > 0) harnesses.pop()?.cleanup();
	});

	it.each([
		{ provider: "github-copilot", errorMessage: COPILOT_413 }, // #4642
		{ provider: "github-copilot", errorMessage: COPILOT_408_BODY_TIMEOUT }, // #13549
		{ provider: "opencode-go", errorMessage: OPENCODE_GO_400 }, // #12625
	])(
		"compacts an image-heavy history and retries after the real $provider error ($errorMessage)",
		async ({ provider, errorMessage }) => {
			const harness = await createHarness({
				provider,
				models: [{ id: `faux-${provider}`, contextWindow: 1_000_000 }],
			});
			harnesses.push(harness);
			// Synthetic base64 only; no image decoding or network calls are involved.
			seedImageHistory(harness, "A".repeat(384 * 1024));
			harness.setResponses([
				(context) => {
					// Larger than OpenCode Go's 48 MiB cap, the higher of the two providers' byte limits.
					expect(Buffer.byteLength(JSON.stringify(context))).toBeGreaterThan(OPENCODE_GO_LIMIT);
					// Throwing produces the zero-usage error seen in the affected session.
					throw new Error(errorMessage);
				},
				// The overflow recovery summarization runs on the compacted, image-free context.
				() => fauxAssistantMessage("The old images have been reviewed. Continue with the recent task."),
				(context) => {
					// The retried request no longer carries the images, so it stays under the byte limit.
					expect(JSON.stringify(context)).not.toContain('"type":"image"');
					return fauxAssistantMessage("Continued after compaction");
				},
			]);

			await harness.session.prompt(RECENT_PROMPT);

			expect(harness.faux.state.callCount).toBe(3);
			expect(harness.eventsOfType("auto_retry_start")).toEqual([]);
			expect(harness.eventsOfType("compaction_start")).toEqual([{ type: "compaction_start", reason: "overflow" }]);
			expect(harness.eventsOfType("compaction_end").at(-1)).toMatchObject({
				reason: "overflow",
				aborted: false,
				willRetry: true,
			});
			// The session continued to a final answer instead of resending the oversized request.
			expect(harness.session.getLastAssistantText()).toBe("Continued after compaction");
		},
	);

	it("recovers from 413 in a short session by omitting oldest images when nothing can be summarized", async () => {
		const harness = await createHarness({
			provider: "github-copilot",
			models: [{ id: "faux-copilot-gemini", contextWindow: 1_048_576 }],
		});
		harnesses.push(harness);

		const timestamp = Date.now() - 5_000;
		const model = harness.getModel();
		const imageChunk = "B".repeat(900 * 1024);
		// 6 images = 5.4 MiB (> 5 MiB cap), while estimated tokens = 6 * 1200 = 7,200 (< 20,000 keepRecentTokens).
		harness.sessionManager.appendMessage({ role: "user", content: "Check screenshots", timestamp });
		harness.sessionManager.appendMessage({
			...fauxAssistantMessage(fauxToolCall("read", { path: "shots" }, { id: "shots-call" }), {
				stopReason: "toolUse",
				timestamp,
			}),
			provider: model.provider,
			api: model.api,
			model: model.id,
		});
		const toolEntryId = harness.sessionManager.appendMessage({
			role: "toolResult",
			toolCallId: "shots-call",
			toolName: "read",
			content: Array.from(
				{ length: 6 },
				(_, i): ImageContent => ({
					type: "image",
					mimeType: "image/png",
					data: `${i}${imageChunk}`,
				}),
			),
			isError: false,
			timestamp,
		});
		harness.session.refreshContext();

		const byteLimit = 5 * 1024 * 1024;
		harness.setResponses([
			(context) => {
				expect(Buffer.byteLength(JSON.stringify(context))).toBeGreaterThan(byteLimit);
				throw new Error(COPILOT_CHAT_413);
			},
			(context) => {
				const serialized = JSON.stringify(context);
				expect(Buffer.byteLength(serialized)).toBeLessThan(byteLimit);
				expect(serialized).toContain("[Image omitted to fit provider request size limit]");
				// Newer screenshots remain visible to the model.
				expect(serialized).toContain(`5${imageChunk.slice(0, 32)}`);
				return fauxAssistantMessage("Recovered without bricking the session");
			},
		]);

		await harness.session.prompt("What do the screenshots show?");

		expect(harness.faux.state.callCount).toBe(2);
		expect(harness.session.getLastAssistantText()).toBe("Recovered without bricking the session");
		// Raw transcript history still preserves all 6 original images.
		const rawToolEntry = harness.sessionManager.getEntry(toolEntryId);
		if (rawToolEntry?.type !== "message" || rawToolEntry.message.role !== "toolResult") {
			throw new Error("expected persisted toolResult entry");
		}
		expect(rawToolEntry.message.content.filter((b) => b.type === "image")).toHaveLength(6);
	});

	it("prunes kept-tail images when overflow compaction alone leaves the tail above half the image bytes", async () => {
		const harness = await createHarness({
			provider: "github-copilot",
			models: [{ id: "faux-copilot-gemini", contextWindow: 1_048_576 }],
		});
		harnesses.push(harness);

		const timestamp = Date.now() - 10_000;
		const model = harness.getModel();
		const imageChunk = "C".repeat(800 * 1024);
		// Older text turn so prepareCompaction has messages to summarize, followed by 7 recent images (5.6 MiB)
		// plus ~13k text tokens (> 20k total with 8.4k image tokens) so compaction cuts before the recent turn
		// and keeps all 7 images in the retained tail.
		harness.sessionManager.appendMessage({ role: "user", content: "Earlier notes", timestamp });
		harness.sessionManager.appendMessage({
			...fauxAssistantMessage("Noted earlier context", { timestamp }),
			provider: model.provider,
			api: model.api,
			model: model.id,
		});
		harness.sessionManager.appendMessage({
			role: "user",
			content: `Inspect recent UI: ${"x".repeat(52_000)}`,
			timestamp,
		});
		harness.sessionManager.appendMessage({
			...fauxAssistantMessage(fauxToolCall("read", { path: "recent-ui" }, { id: "recent-ui" }), {
				stopReason: "toolUse",
				timestamp,
			}),
			provider: model.provider,
			api: model.api,
			model: model.id,
		});
		harness.sessionManager.appendMessage({
			role: "toolResult",
			toolCallId: "recent-ui",
			toolName: "read",
			content: Array.from(
				{ length: 7 },
				(): ImageContent => ({
					type: "image",
					mimeType: "image/png",
					data: imageChunk,
				}),
			),
			isError: false,
			timestamp,
		});
		harness.sessionManager.appendMessage({
			...fauxAssistantMessage("Reviewed the 7 screenshots", { timestamp }),
			provider: model.provider,
			api: model.api,
			model: model.id,
		});
		harness.session.refreshContext();

		const byteLimit = 5 * 1024 * 1024;
		harness.setResponses([
			(context) => {
				expect(Buffer.byteLength(JSON.stringify(context))).toBeGreaterThan(byteLimit);
				throw new Error(COPILOT_CHAT_413);
			},
			() => fauxAssistantMessage("Summary of earlier notes."),
			(context) => {
				expect(Buffer.byteLength(JSON.stringify(context))).toBeLessThan(byteLimit);
				return fauxAssistantMessage("Continued with trimmed kept-tail images");
			},
		]);

		await harness.session.prompt("Apply the fix");

		expect(harness.faux.state.callCount).toBe(3);
		expect(harness.session.getLastAssistantText()).toBe("Continued with trimmed kept-tail images");
	});

	it("halves remaining images across tighter 413 caps and terminates when no images remain", async () => {
		const harness = await createHarness({
			provider: "github-copilot",
			models: [{ id: "faux-strict-proxy", contextWindow: 1_000_000 }],
		});
		harnesses.push(harness);

		const timestamp = Date.now() - 5_000;
		const model = harness.getModel();
		const imageChunk = "D".repeat(1024 * 1024);
		harness.sessionManager.appendMessage({ role: "user", content: "Inspect", timestamp });
		harness.sessionManager.appendMessage({
			...fauxAssistantMessage(fauxToolCall("read", { path: "imgs" }, { id: "imgs" }), {
				stopReason: "toolUse",
				timestamp,
			}),
			provider: model.provider,
			api: model.api,
			model: model.id,
		});
		harness.sessionManager.appendMessage({
			role: "toolResult",
			toolCallId: "imgs",
			toolName: "read",
			content: Array.from(
				{ length: 4 },
				(): ImageContent => ({
					type: "image",
					mimeType: "image/png",
					data: imageChunk,
				}),
			),
			isError: false,
			timestamp,
		});
		harness.session.refreshContext();

		// Proxy cap is 1.5 MiB: 4 MiB -> 2 MiB (still 413) -> 1 MiB (succeeds).
		const strictLimit = Math.floor(1.5 * 1024 * 1024);
		harness.setResponses([
			(context) => {
				if (Buffer.byteLength(JSON.stringify(context)) > strictLimit) throw new Error(COPILOT_CHAT_413);
				return fauxAssistantMessage("unexpected");
			},
			(context) => {
				if (Buffer.byteLength(JSON.stringify(context)) > strictLimit) throw new Error(COPILOT_CHAT_413);
				return fauxAssistantMessage("unexpected");
			},
			(context) => {
				expect(Buffer.byteLength(JSON.stringify(context))).toBeLessThan(strictLimit);
				return fauxAssistantMessage("Fit under 1.5 MiB");
			},
		]);

		await harness.session.prompt("Go");
		expect(harness.faux.state.callCount).toBe(3);
		expect(harness.session.getLastAssistantText()).toBe("Fit under 1.5 MiB");
	});

	it("proactively omits oldest images before hitting 413 or compacting when inputLimits.maxRequestBytes is set", async () => {
		const maxRequestBytes = 5 * 1024 * 1024;
		const harness = await createHarness({
			provider: "github-copilot",
			models: [
				{
					id: "gemini-4-carbon",
					contextWindow: 1_048_576,
					inputLimits: { maxRequestBytes },
				},
			],
		});
		harnesses.push(harness);

		const timestamp = Date.now() - 5_000;
		const model = harness.getModel();
		const imageChunk = "E".repeat(800 * 1024);
		harness.sessionManager.appendMessage({ role: "user", content: "Important code context to preserve", timestamp });
		harness.sessionManager.appendMessage({
			...fauxAssistantMessage(fauxToolCall("read", { path: "ui" }, { id: "ui-call" }), {
				stopReason: "toolUse",
				timestamp,
			}),
			provider: model.provider,
			api: model.api,
			model: model.id,
		});
		harness.sessionManager.appendMessage({
			role: "toolResult",
			toolCallId: "ui-call",
			toolName: "read",
			content: Array.from(
				{ length: 6 },
				(_, i): ImageContent => ({
					type: "image",
					mimeType: "image/png",
					data: `${i}${imageChunk}`,
				}),
			),
			isError: false,
			timestamp,
		});
		harness.session.refreshContext();

		harness.setResponses([
			(context) => {
				const serialized = JSON.stringify(context);
				expect(Buffer.byteLength(serialized)).toBeLessThan(maxRequestBytes);
				expect(serialized).toContain("Important code context to preserve");
				expect(serialized).toContain(`5${imageChunk.slice(0, 32)}`);
				return fauxAssistantMessage("Succeeded on first try without compaction");
			},
		]);

		await harness.session.prompt("Continue editing");

		expect(harness.faux.state.callCount).toBe(1);
		expect(harness.eventsOfType("compaction_start")).toEqual([]);
		expect(harness.session.getLastAssistantText()).toBe("Succeeded on first try without compaction");
	});

	it("terminates without looping when a repeated 413 has no remaining images to omit", async () => {
		const harness = await createHarness({
			provider: "github-copilot",
			models: [{ id: "faux-copilot", contextWindow: 1_000_000 }],
		});
		harnesses.push(harness);
		seedImageHistory(harness, "F".repeat(384 * 1024));
		harness.setResponses([
			() => {
				throw new Error(COPILOT_CHAT_413);
			},
			() => fauxAssistantMessage("Compacted summary without images."),
			() =>
				fauxAssistantMessage("", {
					stopReason: "error",
					errorMessage: COPILOT_CHAT_413,
					timestamp: Date.now() + 10_000,
				}),
		]);

		await harness.session.prompt(RECENT_PROMPT);

		// 1 initial attempt + 1 summary + 1 retried attempt, then stops because 0 images remain.
		expect(harness.faux.state.callCount).toBe(3);
		expect(harness.eventsOfType("compaction_end").at(-1)).toMatchObject({
			reason: "overflow",
			willRetry: false,
			errorMessage: expect.stringContaining("Context overflow recovery failed after one compact-and-retry attempt"),
		});
	});

	it("does not retry when overflow summarization itself fails", async () => {
		const harness = await createHarness({
			provider: "github-copilot",
			models: [{ id: "faux-copilot", contextWindow: 1_000_000 }],
		});
		harnesses.push(harness);
		seedImageHistory(harness, "G".repeat(384 * 1024));
		harness.setResponses([
			() => {
				throw new Error(COPILOT_CHAT_413);
			},
			() => {
				throw new Error("401 Unauthorized");
			},
		]);

		await harness.session.prompt(RECENT_PROMPT);

		expect(harness.faux.state.callCount).toBe(2);
		expect(harness.eventsOfType("compaction_end").at(-1)).toMatchObject({
			reason: "overflow",
			willRetry: false,
			errorMessage: expect.stringContaining("Context overflow recovery failed"),
		});
	});

	it("bounds retries and preserves unsent turn_end extension images across persistent 413s", async () => {
		const injectedExtensionData = "H".repeat(512 * 1024);
		let turnCount = 0;
		const receivedLatestUnsentFlags: boolean[] = [];
		const harness = await createHarness({
			provider: "github-copilot",
			models: [{ id: "faux-copilot", contextWindow: 1_000_000 }],
			extensionFactories: [
				(pi) => {
					pi.on("turn_end", () => ({
						entries: [
							{
								type: "custom_message",
								customType: "error-screenshot",
								content: [
									{
										type: "image",
										mimeType: "image/png",
										data: `TURN${++turnCount}_${injectedExtensionData}`,
									},
								],
								display: false,
							},
						],
					}));
				},
			],
		});
		harnesses.push(harness);
		// Seed 8 small pre-existing images (8 * 16 KiB) so all 4 bounded halving steps are exercised,
		// while turn_end appends a larger 512 KiB unsent screenshot after every failed turn.
		harness.sessionManager.appendMessage({
			role: "user",
			content: [
				{ type: "text", text: "Initial images" },
				...Array.from(
					{ length: 8 },
					(_, i): ImageContent => ({
						type: "image",
						mimeType: "image/png",
						data: `${i}${"p".repeat(16 * 1024)}`,
					}),
				),
			],
			timestamp: Date.now() - 5_000,
		});
		harness.session.refreshContext();

		let seq = 1;
		harness.setResponses(
			Array.from({ length: 10 }, (_, callIdx) => (context) => {
				if (callIdx > 0) {
					receivedLatestUnsentFlags.push(JSON.stringify(context).includes(`TURN${callIdx}_`));
				}
				return fauxAssistantMessage("", {
					stopReason: "error",
					errorMessage: COPILOT_CHAT_413,
					timestamp: Date.now() + seq++ * 10_000,
				});
			}),
		);

		await harness.session.prompt("Continue");

		// 1 initial attempt + 4 bounded image-omission retries = 5 total calls, never unbounded.
		expect(harness.faux.state.callCount).toBe(5);
		expect(receivedLatestUnsentFlags).toEqual([true, true, true, true]);
		// Each recovery leaves that turn's newly appended unsent custom_message untouched, so the final
		// unsent turn_end custom_message remains intact with its image in the projected context.
		const latestCustomEntry = harness.sessionManager
			.getEntries()
			.filter((e) => e.type === "custom_message")
			.at(-1)!;
		const targetedByReplacement = new Set(
			harness.sessionManager
				.getEntries()
				.filter((e) => e.type === "context_edit" && e.replacement !== null)
				.map((e) => (e.type === "context_edit" ? e.targetId : "")),
		);
		expect(targetedByReplacement.has(latestCustomEntry.id)).toBe(false);
		expect(JSON.stringify(harness.sessionManager.buildSessionProjection().messages)).toContain(
			injectedExtensionData.slice(0, 64),
		);
		expect(harness.eventsOfType("compaction_end").at(-1)).toMatchObject({
			reason: "overflow",
			willRetry: false,
			errorMessage: expect.stringContaining("Context overflow recovery failed after compacting or omitting images"),
		});
	});

	it("preserves token-overflow recovery on an over-budget prompt that underwent proactive image omission", async () => {
		const harness = await createHarness({
			provider: "github-copilot",
			settings: { images: { autoResize: false } },
			models: [
				{
					id: "faux-capped",
					contextWindow: 1_000_000,
					inputLimits: { maxRequestBytes: 5 * 1024 * 1024 },
				},
			],
		});
		harnesses.push(harness);

		const largeImg: ImageContent = {
			type: "image",
			mimeType: "image/png",
			data: "J".repeat(2_300_000),
		};
		harness.setResponses([
			() => {
				throw new Error("Your input exceeds the context window of this model");
			},
			() => fauxAssistantMessage("Summarized over-budget initial prompt."),
			() => fauxAssistantMessage("Recovered after proactive image omission and token overflow"),
		]);

		await harness.session.prompt(`Large prompt: ${"x".repeat(85_000)}`, {
			images: [largeImg, largeImg],
		});

		const replacementEdits = harness.sessionManager
			.getEntries()
			.filter((e) => e.type === "context_edit" && e.replacement !== null);
		expect(replacementEdits.length).toBeGreaterThan(0);
		expect(harness.faux.state.callCount).toBe(3);
		expect(harness.session.getLastAssistantText()).toBe(
			"Recovered after proactive image omission and token overflow",
		);
	});

	it("does not omit stored images when images.blockImages is enabled or the model is text-only", async () => {
		const blockedHarness = await createHarness({
			provider: "github-copilot",
			settings: { images: { blockImages: true } },
			models: [
				{
					id: "gemini-4-carbon",
					contextWindow: 1_048_576,
					inputLimits: { maxRequestBytes: 100 * 1024 },
				},
			],
		});
		harnesses.push(blockedHarness);
		blockedHarness.sessionManager.appendMessage({
			role: "user",
			content: [
				{ type: "text", text: "Blocked image" },
				{ type: "image", mimeType: "image/png", data: "K".repeat(200 * 1024) },
			],
			timestamp: Date.now() - 1_000,
		});
		blockedHarness.session.refreshContext();
		blockedHarness.setResponses([fauxAssistantMessage("Answered with blockImages on")]);
		await blockedHarness.session.prompt("Hello");
		expect(blockedHarness.sessionManager.getEntries().filter((e) => e.type === "context_edit")).toEqual([]);

		const textOnlyHarness = await createHarness({
			provider: "github-copilot",
			models: [
				{
					id: "text-only-model",
					input: ["text"],
					contextWindow: 1_048_576,
					inputLimits: { maxRequestBytes: 100 * 1024 },
				},
			],
		});
		harnesses.push(textOnlyHarness);
		textOnlyHarness.sessionManager.appendMessage({
			role: "user",
			content: [
				{ type: "text", text: "Image in history on text-only model" },
				{ type: "image", mimeType: "image/png", data: "L".repeat(200 * 1024) },
			],
			timestamp: Date.now() - 1_000,
		});
		textOnlyHarness.session.refreshContext();
		textOnlyHarness.setResponses([
			() => {
				throw new Error(COPILOT_CHAT_413);
			},
		]);
		await textOnlyHarness.session.prompt("Hello");
		expect(
			textOnlyHarness.sessionManager.getEntries().filter((e) => e.type === "context_edit" && e.replacement !== null),
		).toEqual([]);
	});

	it("evaluates maxRequestBytes against the model chosen by prepareRequest across continuations without calling the hook twice", async () => {
		const harness = await createHarness({
			provider: "github-copilot",
			models: [
				{
					id: "small-cap",
					contextWindow: 1_000_000,
					inputLimits: { maxRequestBytes: 5 * 1024 * 1024 },
				},
				{
					id: "large-cap",
					contextWindow: 1_000_000,
					inputLimits: { maxRequestBytes: 32 * 1024 * 1024 },
				},
			],
		});
		harnesses.push(harness);

		const largeModel = harness.faux.models.find((m) => m.id === "large-cap")!;
		const smallModel = harness.faux.models.find((m) => m.id === "small-cap")!;
		let targetModel = largeModel;
		let restrictTools = false;
		let hookCalls = 0;
		const prepareRequest = harness.session.agent.prepareRequest!;
		harness.session.agent.prepareRequest = async (req, signal) => {
			hookCalls++;
			const prepared = await prepareRequest(req, signal);
			return {
				...prepared,
				context: {
					...prepared!.context!,
					...(restrictTools ? { tools: [] } : {}),
				},
				model: targetModel,
			};
		};

		const imageChunk = "M".repeat(2_300_000);
		harness.sessionManager.appendMessage({
			role: "user",
			content: [
				{ type: "text", text: "3 images = 6.9 MiB" },
				{ type: "image", mimeType: "image/png", data: `1${imageChunk}` },
				{ type: "image", mimeType: "image/png", data: `2${imageChunk}` },
				{ type: "image", mimeType: "image/png", data: `3${imageChunk}` },
			],
			timestamp: Date.now() - 2_000,
		});
		harness.session.refreshContext();

		const observedBytes: number[] = [];
		harness.setResponses([
			(context) => {
				observedBytes.push(Buffer.byteLength(JSON.stringify(context)));
				return fauxAssistantMessage(fauxToolCall("bash", { command: "echo ok", timeout: null }, { id: "c1" }), {
					stopReason: "toolUse",
				});
			},
			(context) => {
				observedBytes.push(Buffer.byteLength(JSON.stringify(context)));
				return fauxAssistantMessage("Kept across continuation for large-cap");
			},
			(context) => {
				observedBytes.push(Buffer.byteLength(JSON.stringify(context)));
				return fauxAssistantMessage(
					fauxToolCall("bash", { command: "echo forbidden", timeout: null }, { id: "c2" }),
					{
						stopReason: "toolUse",
					},
				);
			},
			(context) => {
				observedBytes.push(Buffer.byteLength(JSON.stringify(context)));
				return fauxAssistantMessage("Pruned for small-cap with restricted tools preserved");
			},
		]);

		// Selected model is small-cap (5 MiB), redirected via public wrapper to large-cap (32 MiB) across a tool continuation.
		await harness.session.prompt("First request");
		expect(hookCalls).toBe(2);
		expect(harness.session.getLastAssistantText()).toBe("Kept across continuation for large-cap");
		expect(observedBytes[0]).toBeGreaterThan(6 * 1024 * 1024);
		expect(observedBytes[1]).toBeGreaterThan(6 * 1024 * 1024);

		// Redirecting to small-cap (5 MiB) with tools: [] prunes below 5 MiB while preserving tools: [].
		targetModel = smallModel;
		restrictTools = true;
		await harness.session.prompt("Second request");
		expect(hookCalls).toBe(4);
		expect(harness.session.getLastAssistantText()).toBe("Pruned for small-cap with restricted tools preserved");
		expect(observedBytes[2]).toBeLessThan(5 * 1024 * 1024);
		const toolError = harness.session.messages.find(
			(m) => m.role === "toolResult" && m.toolCallId === "c2" && m.isError,
		);
		expect(toolError).toBeDefined();
	});

	it("preserves unsent turn_end context_edit replacement images on earlier entries during 413 recovery", async () => {
		let userEntryId = "";
		let edited = false;
		const unsentImage = "U".repeat(256 * 1024);
		const harness = await createHarness({
			provider: "github-copilot",
			models: [{ id: "faux-copilot", contextWindow: 1_000_000 }],
			extensionFactories: [
				(pi) => {
					pi.on("turn_end", () => {
						if (edited) return;
						edited = true;
						return {
							entries: [
								{
									type: "context_edit",
									targetId: userEntryId,
									replacement: {
										content: [
											{ type: "text", text: "Replaced with unsent screenshot" },
											{ type: "image", mimeType: "image/png", data: unsentImage },
										],
									},
								},
							],
						};
					});
				},
			],
		});
		harnesses.push(harness);

		userEntryId = harness.sessionManager.appendMessage({
			role: "user",
			content: "Earlier prompt without images",
			timestamp: Date.now() - 5_000,
		});
		const model = harness.getModel();
		harness.sessionManager.appendMessage({
			...fauxAssistantMessage(fauxToolCall("read", { path: "old" }, { id: "old-read" }), {
				stopReason: "toolUse",
				timestamp: Date.now() - 4_000,
			}),
			provider: model.provider,
			api: model.api,
			model: model.id,
		});
		harness.sessionManager.appendMessage({
			role: "toolResult",
			toolCallId: "old-read",
			toolName: "read",
			content: [
				{ type: "image", mimeType: "image/png", data: "V".repeat(512 * 1024) },
				{ type: "image", mimeType: "image/png", data: "W".repeat(512 * 1024) },
			],
			isError: false,
			timestamp: Date.now() - 3_500,
		});
		harness.session.refreshContext();

		let retrySawUnsentReplacement = false;
		harness.setResponses([
			() => {
				throw new Error(COPILOT_CHAT_413);
			},
			(context) => {
				retrySawUnsentReplacement = JSON.stringify(context).includes(unsentImage.slice(0, 64));
				return fauxAssistantMessage("Recovered keeping unsent replacement image");
			},
		]);

		await harness.session.prompt("Continue");

		expect(retrySawUnsentReplacement).toBe(true);
		expect(harness.session.getLastAssistantText()).toBe("Recovered keeping unsent replacement image");
	});

	it("proactively compacts a resumed text-only session exceeding maxRequestBytes on the first prompt", async () => {
		const maxRequestBytes = 150 * 1024;
		const harness = await createHarness({
			provider: "github-copilot",
			models: [
				{
					id: "gemini-4-carbon",
					contextWindow: 1_048_576,
					inputLimits: { maxRequestBytes },
				},
			],
		});
		harnesses.push(harness);

		const model = harness.getModel();
		harness.sessionManager.appendMessage({
			role: "user",
			content: `Older text history: ${"T".repeat(100 * 1024)}`,
			timestamp: Date.now() - 6_000,
		});
		harness.sessionManager.appendMessage({
			...fauxAssistantMessage("Acknowledged older text", { timestamp: Date.now() - 5_000 }),
			provider: model.provider,
			api: model.api,
			model: model.id,
		});
		harness.sessionManager.appendMessage({
			role: "user",
			content: `Recent notes: ${"R".repeat(85 * 1024)}`,
			timestamp: Date.now() - 4_000,
		});
		harness.sessionManager.appendMessage({
			...fauxAssistantMessage("Acknowledged recent notes", { timestamp: Date.now() - 3_000 }),
			provider: model.provider,
			api: model.api,
			model: model.id,
		});
		harness.session.refreshContext();

		const observedBytes: number[] = [];
		harness.setResponses([
			() => fauxAssistantMessage("Summary of large text history."),
			(context) => {
				observedBytes.push(Buffer.byteLength(JSON.stringify(context)));
				return fauxAssistantMessage("Answered within byte cap");
			},
		]);

		await harness.session.prompt("Next question");

		expect(harness.eventsOfType("compaction_start")).toEqual([{ type: "compaction_start", reason: "threshold" }]);
		expect(harness.session.getLastAssistantText()).toBe("Answered within byte cap");
		expect(observedBytes).toHaveLength(1);
		expect(observedBytes[0]).toBeLessThan(maxRequestBytes);
	});

	it("does not commit image omissions when aborted during before_agent_start on a resumed 413 branch", async () => {
		const harness = await createHarness({
			provider: "github-copilot",
			models: [
				{
					id: "gemini-4-carbon",
					contextWindow: 1_048_576,
					inputLimits: { maxRequestBytes: 5 * 1024 * 1024 },
				},
			],
			extensionFactories: [
				(pi) => {
					pi.on("before_agent_start", () => {
						void harness.session.abort();
					});
				},
			],
		});
		harnesses.push(harness);

		const model = harness.getModel();
		harness.sessionManager.appendMessage({
			role: "user",
			content: [
				{ type: "text", text: "Existing screenshots" },
				{ type: "image", mimeType: "image/png", data: "N".repeat(2_500_000) },
				{ type: "image", mimeType: "image/png", data: "P".repeat(2_500_000) },
			],
			timestamp: Date.now() - 3_000,
		});
		// Retained trailing 413 error on the resumed branch.
		harness.sessionManager.appendMessage({
			...fauxAssistantMessage("", {
				stopReason: "error",
				errorMessage: COPILOT_CHAT_413,
				timestamp: Date.now() - 2_000,
			}),
			provider: model.provider,
			api: model.api,
			model: model.id,
		});
		harness.session.refreshContext();

		await harness.session.prompt("Cancelled prompt");

		const replacementEdits = harness.sessionManager
			.getEntries()
			.filter((e) => e.type === "context_edit" && e.replacement !== null);
		expect(replacementEdits).toEqual([]);
	});
});
