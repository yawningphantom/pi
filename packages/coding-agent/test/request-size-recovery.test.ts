import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { fauxAssistantMessage, fauxToolCall } from "@earendil-works/pi-ai";
import { describe, expect, it } from "vitest";
import {
	countProjectedImageBytes,
	estimateMessagesRequestBytes,
	IMAGE_OMITTED_FOR_REQUEST_SIZE_PLACEHOLDER,
	planImageOmissionEdits,
} from "../src/core/request-size-recovery.ts";
import { SessionManager } from "../src/core/session-manager.ts";

describe("request-size-recovery", () => {
	it("folds system patches and excludes cross-model thinking and failed assistant turns", () => {
		const sameModelAssistant = {
			...fauxAssistantMessage([
				{ type: "thinking", thinking: "T".repeat(2_000), thinkingSignature: "S".repeat(8_000) },
			]),
			provider: "github-copilot",
			api: "openai-completions" as const,
			model: "gemini-4-carbon",
		};
		const otherModelAssistant = {
			...fauxAssistantMessage([
				{ type: "thinking", thinking: "X".repeat(30_000), thinkingSignature: "O".repeat(20_000) },
			]),
			provider: "github-copilot",
			api: "openai-responses" as const,
			model: "gpt-6.3-astra",
		};
		const erroredAssistant = {
			...fauxAssistantMessage("E".repeat(25_000), { stopReason: "error", errorMessage: "failed" }),
			provider: "github-copilot",
			api: "openai-completions" as const,
			model: "gemini-4-carbon",
		};
		const messages: AgentMessage[] = [
			{
				role: "system",
				content: "",
				sections: { a: "A".repeat(4_000), b: "B".repeat(4_000) },
				timestamp: 1,
			},
			{
				role: "system",
				content: "",
				sections: { b: null },
				timestamp: 2,
			},
			sameModelAssistant,
			otherModelAssistant,
			erroredAssistant,
		];

		const estimate = estimateMessagesRequestBytes(messages, {
			model: {
				provider: "github-copilot",
				api: "openai-completions",
				id: "gemini-4-carbon",
				input: ["text", "image"],
			},
		});
		// Section "a" (4k) + same-model thinking+signature (10k) = ~14k; removed section "b", cross-model thinking, and error turn are excluded.
		expect(estimate).toBeGreaterThan(14_000);
		expect(estimate).toBeLessThan(16_000);
	});

	it("excludes image bytes when blockImages is enabled or the model is text-only, and accounts for JSON escaping", () => {
		const imageMessage: AgentMessage = {
			role: "user",
			content: [
				{ type: "text", text: "\\".repeat(2_000) },
				{ type: "image", mimeType: "image/png", data: "I".repeat(50_000) },
			],
			timestamp: 1,
		};
		const toolCallAssistant = {
			...fauxAssistantMessage(fauxToolCall("write", { content: "\\".repeat(2_000) })),
			provider: "github-copilot",
			api: "openai-completions" as const,
			model: "gemini-4-carbon",
		};

		const visionEstimate = estimateMessagesRequestBytes([imageMessage, toolCallAssistant], {
			model: {
				provider: "github-copilot",
				api: "openai-completions",
				id: "gemini-4-carbon",
				input: ["text", "image"],
			},
		});
		const blockedEstimate = estimateMessagesRequestBytes([imageMessage, toolCallAssistant], {
			model: {
				provider: "github-copilot",
				api: "openai-completions",
				id: "gemini-4-carbon",
				input: ["text", "image"],
			},
			blockImages: true,
		});
		const textOnlyEstimate = estimateMessagesRequestBytes([imageMessage, toolCallAssistant], {
			model: {
				provider: "github-copilot",
				api: "openai-completions",
				id: "text-only-model",
				input: ["text"],
			},
		});

		expect(visionEstimate).toBeGreaterThan(60_000);
		// 2k backslashes -> 4k escaped in user text + 8k double-escaped in OpenAI tool arguments (~12k total), without the 50k image.
		expect(blockedEstimate).toBeGreaterThan(12_000);
		expect(blockedEstimate).toBeLessThan(15_000);
		expect(textOnlyEstimate).toBe(blockedEstimate);
	});

	it("omits oldest editable images while skipping non-editable legacy message/custom entries", () => {
		const manager = SessionManager.inMemory();
		// Legacy message entry with role "custom" is not accepted by appendContextEdit and must be skipped.
		manager.appendMessage({
			role: "custom",
			customType: "legacy-hook",
			content: [{ type: "image", mimeType: "image/png", data: "L".repeat(5_000) }],
			display: true,
			timestamp: 0,
		});
		const customEntryId = manager.appendCustomMessageEntry(
			"extension-shot",
			[
				{ type: "text", text: "tiny icon" },
				{ type: "image", mimeType: "image/png", data: "x".repeat(100) },
			],
			true,
		);
		const toolEntryId = manager.appendMessage({
			role: "toolResult",
			toolCallId: "call-1",
			toolName: "read",
			content: [
				{ type: "text", text: "two screenshots" },
				{ type: "image", mimeType: "image/png", data: "y".repeat(4_000) },
				{ type: "image", mimeType: "image/png", data: "z".repeat(4_000) },
			],
			isError: false,
			timestamp: 2,
		});

		const before = manager.buildSessionProjection();
		expect(countProjectedImageBytes(before)).toEqual({ imageCount: 3, imageBytes: 8_100 });

		const planned = planImageOmissionEdits(before, 4_050, 1);
		expect(planned.prunedImages).toBe(2);
		expect(planned.edits.map((edit) => edit.targetId)).toEqual([customEntryId, toolEntryId]);

		for (const edit of planned.edits) {
			manager.appendContextEdit(edit.targetId, edit.replacement);
		}
		const after = manager.buildSessionProjection();
		expect(countProjectedImageBytes(after)).toEqual({ imageCount: 1, imageBytes: 4_000 });
		expect(JSON.stringify(after.messages)).toContain(IMAGE_OMITTED_FOR_REQUEST_SIZE_PLACEHOLDER);
		expect(estimateMessagesRequestBytes(after.messages)).toBeLessThan(estimateMessagesRequestBytes(before.messages));
		expect(planImageOmissionEdits(after, 4_050, 1)).toEqual({ edits: [], prunedImages: 0 });
		// Restricting allowedTargetIds leaves unlisted entries untouched even at a zero budget.
		expect(planImageOmissionEdits(after, 0, 0, new Set([customEntryId]))).toEqual({ edits: [], prunedImages: 0 });
	});
});
