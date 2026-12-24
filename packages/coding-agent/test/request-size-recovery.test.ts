import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { fauxAssistantMessage } from "@earendil-works/pi-ai";
import { describe, expect, it } from "vitest";
import {
	countProjectedImageBytes,
	estimateMessagesRequestBytes,
	estimateProjectionRequestBytes,
	IMAGE_OMITTED_FOR_REQUEST_SIZE_PLACEHOLDER,
	planImageOmissionEdits,
} from "../src/core/request-size-recovery.ts";
import { SessionManager } from "../src/core/session-manager.ts";

describe("request-size-recovery", () => {
	it("folds system patches and excludes cross-model thinking signatures in byte estimates", () => {
		const sameModelAssistant = {
			...fauxAssistantMessage([{ type: "thinking", thinking: "step", thinkingSignature: "S".repeat(10_000) }]),
			provider: "github-copilot",
			model: "gemini-4-carbon",
		};
		const otherModelAssistant = {
			...fauxAssistantMessage([{ type: "thinking", thinking: "step", thinkingSignature: "O".repeat(20_000) }]),
			provider: "github-copilot",
			model: "gpt-6.3-astra",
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
		];

		const estimate = estimateMessagesRequestBytes(messages, {
			provider: "github-copilot",
			id: "gemini-4-carbon",
		});
		// Section "a" (4k) + same-model signature (10k) = ~14k; removed section "b" (4k) and cross-model signature (20k) are excluded.
		expect(estimate).toBeGreaterThan(14_000);
		expect(estimate).toBeLessThan(16_000);
	});

	it("omits oldest images across entries while respecting minRetainedImages and tiny leading images", () => {
		const manager = SessionManager.inMemory();
		const firstId = manager.appendMessage({
			role: "user",
			content: [
				{ type: "text", text: "tiny icon" },
				{ type: "image", mimeType: "image/png", data: "x".repeat(100) },
			],
			timestamp: 1,
		});
		const secondId = manager.appendMessage({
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

		// Budget 4,050 bytes: omitting only the 100-byte icon leaves 8,000 > 4,050, so the first 4,000-byte image
		// must also be omitted while the newest 4,000-byte image is kept.
		const planned = planImageOmissionEdits(before, 4_050, 1);
		expect(planned.prunedImages).toBe(2);
		expect(planned.edits.map((edit) => edit.targetId)).toEqual([firstId, secondId]);

		for (const edit of planned.edits) {
			manager.appendContextEdit(edit.targetId, edit.replacement);
		}
		const after = manager.buildSessionProjection();
		expect(countProjectedImageBytes(after)).toEqual({ imageCount: 1, imageBytes: 4_000 });
		expect(JSON.stringify(after.messages)).toContain(IMAGE_OMITTED_FOR_REQUEST_SIZE_PLACEHOLDER);
		expect(estimateProjectionRequestBytes(after)).toBeLessThan(estimateProjectionRequestBytes(before));

		// Re-running with the same budget is a no-op.
		expect(planImageOmissionEdits(after, 4_050, 1)).toEqual({ edits: [], prunedImages: 0 });
	});
});
