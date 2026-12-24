// Request byte-size estimation and append-only image omission edits for provider body-size limits and 413 recovery.

import type { AgentMessage } from "@earendil-works/pi-agent-core";
import {
	type Api,
	getCurrentSystemMessage,
	type ImageContent,
	type Model,
	type TextContent,
} from "@earendil-works/pi-ai";
import {
	BRANCH_SUMMARY_PREFIX,
	BRANCH_SUMMARY_SUFFIX,
	bashExecutionToText,
	COMPACTION_SUMMARY_PREFIX,
	COMPACTION_SUMMARY_SUFFIX,
} from "./messages.ts";
import type { ContextEditableContent, SessionProjection } from "./session-manager.ts";

export const IMAGE_OMITTED_FOR_REQUEST_SIZE_PLACEHOLDER = "[Image omitted to fit provider request size limit]";

export const REQUEST_BYTES_TRIGGER_RATIO = 0.85;
export const REQUEST_BYTES_HARD_RATIO = 0.95;
export const REQUEST_BYTES_TARGET_RATIO = 0.5;

export interface RequestByteEstimateOptions {
	model?: Pick<Model<Api>, "provider" | "api" | "id" | "input">;
	blockImages?: boolean;
}

interface ProjectedImageEdit {
	targetId: string;
	replacement: { content: ContextEditableContent };
}

/** Estimate serialized HTTP request body size in bytes for `messages` under `options`. */
export function estimateMessagesRequestBytes(
	messages: readonly AgentMessage[],
	options?: RequestByteEstimateOptions,
): number {
	const imagesTransmitted =
		options?.blockImages !== true && (options?.model ? options.model.input.includes("image") : true);
	const currentSystem = getCurrentSystemMessage(messages);
	let bytes = currentSystem ? estimateMessageRequestBytes(currentSystem, options?.model, imagesTransmitted) : 0;
	for (const message of messages) {
		if (message.role !== "system") {
			bytes += estimateMessageRequestBytes(message, options?.model, imagesTransmitted);
		}
	}
	return bytes;
}

/**
 * Count editable projected `ImageContent` blocks and their total base64 payload bytes.
 * When `allowedTargetIds` is given, only entries whose `sourceEntry.id` is in the set are counted.
 */
export function countProjectedImageBytes(
	projection: SessionProjection,
	allowedTargetIds?: ReadonlySet<string>,
): { imageCount: number; imageBytes: number } {
	let imageCount = 0;
	let imageBytes = 0;
	for (const entry of projection.entries) {
		if (allowedTargetIds && !allowedTargetIds.has(entry.sourceEntry.id)) continue;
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
 * Plan append-only `context_edit` replacements that replace the oldest editable projected
 * `ImageContent` blocks with text placeholders until retained image base64 bytes are at most
 * `maxRetainedImageBytes`, leaving at least `minRetainedImages` newest image blocks untouched.
 */
export function planImageOmissionEdits(
	projection: SessionProjection,
	maxRetainedImageBytes: number,
	minRetainedImages = 0,
	allowedTargetIds?: ReadonlySet<string>,
): { edits: ProjectedImageEdit[]; prunedImages: number } {
	const { imageCount, imageBytes } = countProjectedImageBytes(projection, allowedTargetIds);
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
		if (allowedTargetIds && !allowedTargetIds.has(entry.sourceEntry.id)) continue;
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

function estimateJsonStringBytes(text: string): number {
	let extra = 2;
	for (let i = 0; i < text.length; i++) {
		const code = text.charCodeAt(i);
		if (
			code === 0x22 ||
			code === 0x5c ||
			code === 0x08 ||
			code === 0x09 ||
			code === 0x0a ||
			code === 0x0c ||
			code === 0x0d
		) {
			extra += 1;
		} else if (code < 0x20) {
			extra += 5;
		}
	}
	return Buffer.byteLength(text, "utf8") + extra;
}

function estimateDoubleEncodedJsonStringBytes(text: string): number {
	// Outer string quotes (2) + escaped inner string quotes (4) = 6 base bytes.
	let extra = 6;
	for (let i = 0; i < text.length; i++) {
		const code = text.charCodeAt(i);
		if (code === 0x22 || code === 0x5c) {
			// `"` or `\` -> `\"` or `\\` -> `\\\"` or `\\\\` (+3 bytes).
			extra += 3;
		} else if (code === 0x08 || code === 0x09 || code === 0x0a || code === 0x0c || code === 0x0d) {
			// `\n` -> `\\n` (+2 bytes).
			extra += 2;
		} else if (code < 0x20) {
			// `\u00xx` -> `\\u00xx` (+6 bytes).
			extra += 6;
		}
	}
	return Buffer.byteLength(text, "utf8") + extra;
}

function estimateJsonBytes(value: unknown, extraStringEscapePass = false): number {
	if (typeof value === "string") {
		return extraStringEscapePass ? estimateDoubleEncodedJsonStringBytes(value) : estimateJsonStringBytes(value);
	}
	if (typeof value === "number" || typeof value === "boolean") return 8;
	if (value === null || value === undefined) return 4;
	if (Array.isArray(value)) {
		let bytes = extraStringEscapePass ? 4 : 2;
		for (const item of value) bytes += estimateJsonBytes(item, extraStringEscapePass) + 1;
		return bytes;
	}
	if (typeof value === "object") {
		let bytes = extraStringEscapePass ? 4 : 2;
		const record = value as Record<string, unknown>;
		for (const key in record) {
			if (!Object.hasOwn(record, key)) continue;
			const entry = record[key];
			if (entry !== undefined) {
				const keyBytes = extraStringEscapePass
					? estimateDoubleEncodedJsonStringBytes(key)
					: estimateJsonStringBytes(key);
				bytes += keyBytes + 2 + estimateJsonBytes(entry, extraStringEscapePass);
			}
		}
		return bytes;
	}
	return 0;
}

function estimateTextOrImageContentBytes(
	content: string | readonly (TextContent | ImageContent)[],
	imagesTransmitted: boolean,
): number {
	if (typeof content === "string") return estimateJsonStringBytes(content);
	let bytes = 0;
	for (const block of content) {
		bytes += 48;
		switch (block.type) {
			case "text":
				bytes += estimateJsonStringBytes(block.text);
				break;
			case "image":
				// Base64 is ASCII with no characters requiring JSON escaping.
				// When images are blocked or the model is text-only, providers receive a short text placeholder instead.
				bytes += imagesTransmitted ? block.data.length + block.mimeType.length : 48;
				break;
		}
	}
	return bytes;
}

function doubleEncodesToolArguments(api: Api | undefined): boolean {
	return (
		api === "openai-completions" ||
		api === "openai-responses" ||
		api === "azure-openai-responses" ||
		api === "openai-codex-responses" ||
		api === "mistral-conversations"
	);
}

function estimateMessageRequestBytes(
	message: AgentMessage,
	activeModel: Pick<Model<Api>, "provider" | "api" | "id" | "input"> | undefined,
	imagesTransmitted: boolean,
): number {
	let bytes = 64;
	switch (message.role) {
		case "system": {
			bytes += estimateTextOrImageContentBytes(message.content, imagesTransmitted);
			if (message.sections) {
				for (const section of Object.values(message.sections)) {
					if (section) bytes += estimateJsonStringBytes(section);
				}
			}
			if (message.toolsAdded) bytes += estimateJsonBytes(message.toolsAdded);
			return bytes;
		}
		case "user":
		case "custom":
		case "toolResult":
			return bytes + estimateTextOrImageContentBytes(message.content, imagesTransmitted);
		case "assistant": {
			// Incomplete error/aborted turns are dropped by transformMessages before serialization.
			if (message.stopReason === "error" || message.stopReason === "aborted") return 0;
			const sameModel =
				!activeModel ||
				(message.provider === activeModel.provider &&
					message.api === activeModel.api &&
					message.model === activeModel.id);
			const nestedArgsEscaped = doubleEncodesToolArguments(activeModel?.api ?? message.api);
			for (const block of message.content) {
				bytes += 48;
				switch (block.type) {
					case "text":
						bytes += estimateJsonStringBytes(block.text);
						break;
					case "thinking":
						// Cross-model thinking blocks are dropped in full by transformMessages.
						if (!sameModel) break;
						bytes += estimateJsonStringBytes(block.thinking);
						if (block.thinkingSignature) bytes += estimateJsonStringBytes(block.thinkingSignature);
						break;
					case "toolCall":
						bytes += block.id.length + block.name.length + estimateJsonBytes(block.arguments, nestedArgsEscaped);
						break;
				}
			}
			return bytes;
		}
		case "bashExecution":
			if (message.excludeFromContext) return 0;
			return bytes + estimateJsonStringBytes(bashExecutionToText(message));
		case "branchSummary":
			return (
				bytes +
				BRANCH_SUMMARY_PREFIX.length +
				BRANCH_SUMMARY_SUFFIX.length +
				estimateJsonStringBytes(message.summary)
			);
		case "compactionSummary":
			return (
				bytes +
				COMPACTION_SUMMARY_PREFIX.length +
				COMPACTION_SUMMARY_SUFFIX.length +
				estimateJsonStringBytes(message.summary)
			);
	}
	return 0;
}

function editableImageBlocks(
	entry: SessionProjection["entries"][number],
): readonly (TextContent | ImageContent)[] | undefined {
	const { sourceEntry } = entry;
	// Match SessionManager.appendContextEdit's exact target rule so planned edits never throw.
	const editable =
		sourceEntry.type === "custom_message" ||
		(sourceEntry.type === "message" &&
			(sourceEntry.message.role === "user" || sourceEntry.message.role === "toolResult"));
	if (!editable || entry.messages.length !== 1) return undefined;
	const message = entry.messages[0];
	if (message.role !== "user" && message.role !== "toolResult" && message.role !== "custom") return undefined;
	if (typeof message.content === "string") return undefined;
	return message.content.some((block) => block.type === "image") ? message.content : undefined;
}
