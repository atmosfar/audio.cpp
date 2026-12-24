#pragma once

#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace engine::runtime {

bool wants_speaker_embeddings(const std::unordered_map<std::string, std::string> & options);
bool wants_frame_probabilities(const std::unordered_map<std::string, std::string> & options);

// One F32 tensor named by `tensor_name`, shape [frames, columns], plus `metadata`.
// Throws std::invalid_argument when the values do not fill that shape.
std::vector<std::byte> encode_f32_timeline_safetensors(
    const std::vector<float> & values,
    const std::string & tensor_name,
    int64_t frames,
    int64_t columns,
    const std::string & mismatch_message,
    const std::vector<std::pair<std::string, std::string>> & metadata);

// Serializes a [frames, embedding_dim] F32 timeline as a safetensors file holding one
// tensor, "speaker_embeddings", with the given string __metadata__ entries.
std::vector<std::byte> encode_speaker_embeddings_safetensors(
    const std::vector<float> & embeddings,
    int64_t frames,
    int64_t embedding_dim,
    const std::vector<std::pair<std::string, std::string>> & metadata);

// Serializes a [frames, speakers] F32 timeline as a safetensors file holding one
// tensor, "speaker_probabilities", with the given string __metadata__ entries.
std::vector<std::byte> encode_speaker_probabilities_safetensors(
    const std::vector<float> & probabilities,
    int64_t frames,
    int64_t speakers,
    const std::vector<std::pair<std::string, std::string>> & metadata);

// `extra_metadata` is appended after the standard entries; duplicate keys keep the standard value.
VoiceArtifact speaker_embedding_artifact(
    const std::vector<float> & embeddings,
    int64_t frames,
    int64_t embedding_dim,
    std::string source_family,
    int64_t frame_hop_samples,
    int64_t sample_rate,
    const std::vector<std::pair<std::string, std::string>> & extra_metadata = {});
// `extra_metadata` is appended after the standard entries; duplicate keys keep the standard value.
VoiceArtifact speaker_probability_artifact(
    const std::vector<float> & probabilities,
    int64_t frames,
    int64_t speakers,
    std::string source_family,
    int64_t frame_hop_samples,
    int64_t sample_rate,
    const std::vector<std::pair<std::string, std::string>> & extra_metadata = {});

}  // namespace engine::runtime
