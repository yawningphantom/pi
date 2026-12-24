// Request byte-size estimation and append-only image omission edits for provider body-size limits and 413 recovery.

import type { AgentMessage } from "@earendil-works/pi-agent-core";
import {
	type Api,
	getCurrentSystemMessage,
	type ImageContent,
	type Model,
	type TextContent,
} from "@earendil-works/pi-ai";
import type { ContextEditableContent, SessionProjection } from "./session-manager.ts";

export const IMAGE_OMITTED_FOR_REQUEST_SIZE_PLACEHOLDER = "[Image omitted to fit provider request size limit]";

export const REQUEST_BYTES_TRIGGER_RATIO = 0.85;
export const REQUEST_BYTES_HARD_RATIO = 0.95;
export const REQUEST_BYTES_TARGET_RATIO = 0.5;

export interface ProjectedImageEdit {
	targetId: string;
	replacement: { content: ContextEditableContent };
}

/** Estimate serialized HTTP request body size in bytes for `messages` when sent to `activeModel`. */
export function estimateMessagesRequestBytes(
	messages: readonly AgentMessage[],
	activeModel?: Pick<Model<Api>, "provider" | "id">,
): number {
	const currentSystem = getCurrentSystemMessage(messages);
	let bytes = currentSystem ? estimateMessageRequestBytes(currentSystem, activeModel) : 0;
	for (const message of messages) {
		if (message.role !== "system") bytes += estimateMessageRequestBytes(message, activeModel);
	}
	return bytes;
}

/** Estimate serialized HTTP request body size in bytes for `projection` when sent to `activeModel`. */
export function estimateProjectionRequestBytes(
	projection: SessionProjection,
	activeModel?: Pick<Model<Api>, "provider" | "id">,
): number {
	return estimateMessagesRequestBytes(projection.messages, activeModel);
}

/** Count `ImageContent` blocks in `messages`. */
export function countMessagesImages(messages: readonly AgentMessage[]): number {
	let count = 0;
	for (const message of messages) {
		if (message.role !== "user" && message.role !== "toolResult" && message.role !== "custom") continue;
		if (typeof message.content === "string") continue;
		for (const block of message.content) {
			if (block.type === "image") count++;
		}
	}
	return count;
}

/** Count projected `ImageContent` blocks and their total base64 payload bytes across editable entries. */
export function countProjectedImageBytes(projection: SessionProjection): { imageCount: number; imageBytes: number } {
	let imageCount = 0;
	let imageBytes = 0;
	for (const entry of projection.entries) {
		const content = editableImageBlocks(entry);
		if (!content) continue;
		for (const block of content) {
			if (block.type === "image") {
				imageCount++;
				imageBytes += block.data.length;
			}
		}
	}
	return { imageCount, imageBytes };
}

/**
 * Plan append-only `context_edit` replacements that replace the oldest projected `ImageContent`
 * blocks with text placeholders until retained image base64 bytes are at most `maxRetainedImageBytes`,
 * leaving at least `minRetainedImages` newest image blocks untouched.
 */
export function planImageOmissionEdits(
	projection: SessionProjection,
	maxRetainedImageBytes: number,
	minRetainedImages = 0,
): { edits: ProjectedImageEdit[]; prunedImages: number } {
	const { imageCount, imageBytes } = countProjectedImageBytes(projection);
	if (imageCount === 0 || imageBytes <= maxRetainedImageBytes) {
		return { edits: [], prunedImages: 0 };
	}

	const maxPrunableImages = Math.max(0, imageCount - Math.max(0, minRetainedImages));
	if (maxPrunableImages === 0) return { edits: [], prunedImages: 0 };

	let retainedBytes = imageBytes;
	let prunedImages = 0;
	const edits: ProjectedImageEdit[] = [];

	for (const entry of projection.entries) {
		if (retainedBytes <= maxRetainedImageBytes || prunedImages >= maxPrunableImages) break;
		const content = editableImageBlocks(entry);
		if (!content) continue;

		let entryChanged = false;
		const nextContent: (TextContent | ImageContent)[] = [];
		for (const block of content) {
			if (block.type === "image" && retainedBytes > maxRetainedImageBytes && prunedImages < maxPrunableImages) {
				retainedBytes -= block.data.length;
				prunedImages++;
				entryChanged = true;
				nextContent.push({ type: "text", text: IMAGE_OMITTED_FOR_REQUEST_SIZE_PLACEHOLDER });
			} else {
				nextContent.push(block);
			}
		}

		if (entryChanged) {
			edits.push({
				targetId: entry.sourceEntry.id,
				replacement: { content: nextContent },
			});
		}
	}

	return { edits, prunedImages };
}

function estimateJsonBytes(value: unknown): number {
	if (typeof value === "string") return Buffer.byteLength(value, "utf8") + 2;
	if (typeof value === "number" || typeof value === "boolean") return 8;
	if (value === null || value === undefined) return 4;
	if (Array.isArray(value)) {
		let bytes = 2;
		for (const item of value) bytes += estimateJsonBytes(item) + 1;
		return bytes;
	}
	if (typeof value === "object") {
		let bytes = 2;
		const record = value as Record<string, unknown>;
		for (const key in record) {
			if (!Object.hasOwn(record, key)) continue;
			const entry = record[key];
			if (entry !== undefined) bytes += Buffer.byteLength(key, "utf8") + 4 + estimateJsonBytes(entry);
		}
		return bytes;
	}
	return 0;
}

function estimateTextOrImageContentBytes(content: string | readonly (TextContent | ImageContent)[]): number {
	if (typeof content === "string") return Buffer.byteLength(content, "utf8");
	let bytes = 0;
	for (const block of content) {
		bytes += 48;
		switch (block.type) {
			case "text":
				bytes += Buffer.byteLength(block.text, "utf8");
				break;
			case "image":
				// Base64 is ASCII, so string length equals UTF-8 byte length without scanning.
				bytes += block.data.length + block.mimeType.length;
				break;
		}
	}
	return bytes;
}

function estimateMessageRequestBytes(message: AgentMessage, activeModel?: Pick<Model<Api>, "provider" | "id">): number {
	let bytes = 64;
	switch (message.role) {
		case "system": {
			bytes += estimateTextOrImageContentBytes(message.content);
			if (message.sections) {
				for (const section of Object.values(message.sections)) {
					if (section) bytes += Buffer.byteLength(section, "utf8");
				}
			}
			if (message.toolsAdded) bytes += estimateJsonBytes(message.toolsAdded);
			return bytes;
		}
		case "user":
		case "custom":
		case "toolResult":
			return bytes + estimateTextOrImageContentBytes(message.content);
		case "assistant": {
			for (const block of message.content) {
				bytes += 48;
				switch (block.type) {
					case "text":
						bytes += Buffer.byteLength(block.text, "utf8");
						break;
					case "thinking":
						bytes += Buffer.byteLength(block.thinking, "utf8");
						// Cross-model reasoning signatures are stripped before serialization.
						if (
							block.thinkingSignature &&
							(!activeModel || (message.provider === activeModel.provider && message.model === activeModel.id))
						) {
							bytes += Buffer.byteLength(block.thinkingSignature, "utf8");
						}
						break;
					case "toolCall":
						bytes += block.id.length + block.name.length + estimateJsonBytes(block.arguments);
						break;
				}
			}
			return bytes;
		}
		case "bashExecution":
			if (message.excludeFromContext) return 0;
			return bytes + Buffer.byteLength(message.command, "utf8") + Buffer.byteLength(message.output, "utf8");
		case "branchSummary":
		case "compactionSummary":
			return bytes + Buffer.byteLength(message.summary, "utf8");
	}
	return 0;
}

function editableImageBlocks(
	entry: SessionProjection["entries"][number],
): readonly (TextContent | ImageContent)[] | undefined {
	const sourceType = entry.sourceEntry.type;
	if (sourceType !== "message" && sourceType !== "custom_message") return undefined;
	if (entry.messages.length !== 1) return undefined;
	const message = entry.messages[0];
	if (message.role !== "user" && message.role !== "toolResult" && message.role !== "custom") return undefined;
	if (typeof message.content === "string") return undefined;
	return message.content.some((block) => block.type === "image") ? message.content : undefined;
}
