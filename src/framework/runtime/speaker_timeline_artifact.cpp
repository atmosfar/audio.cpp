#include "engine/framework/runtime/speaker_timeline_artifact.h"

#include "engine/framework/io/safetensors.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace engine::runtime {
namespace {

void append_metadata(
    std::vector<std::pair<std::string, std::string>> & metadata,
    const std::vector<std::pair<std::string, std::string>> & extra) {
    for (const auto & entry : extra) {
        if (std::any_of(metadata.begin(), metadata.end(),
                        [&](const auto & existing) { return existing.first == entry.first; })) {
            continue;
        }
        metadata.push_back(entry);
    }
}

}  // namespace

bool wants_speaker_embeddings(const std::unordered_map<std::string, std::string> & options) {
    const auto value = find_option(options, {"return_speaker_embeddings"});
    return value.has_value() && parse_bool_option(*value, "return_speaker_embeddings");
}

bool wants_frame_probabilities(const std::unordered_map<std::string, std::string> & options) {
    const auto value = find_option(options, {"return_frame_probabilities"});
    return value.has_value() && parse_bool_option(*value, "return_frame_probabilities");
}

std::vector<std::byte> encode_f32_timeline_safetensors(
    const std::vector<float> & values,
    const std::string & tensor_name,
    int64_t frames,
    int64_t columns,
    const std::string & mismatch_message,
    const std::vector<std::pair<std::string, std::string>> & metadata) {
    if (frames < 0 || columns <= 0 ||
        values.size() != static_cast<size_t>(frames) * static_cast<size_t>(columns)) {
        throw std::invalid_argument(mismatch_message);
    }
    engine::io::SafeTensorWriteEntry entry{tensor_name, "F32", {frames, columns}, {}};
    const auto * data = reinterpret_cast<const unsigned char *>(values.data());
    entry.data.assign(data, data + values.size() * sizeof(float));
    const auto bytes = engine::io::encode_safetensors({entry}, metadata);
    std::vector<std::byte> out(bytes.size());
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

std::vector<std::byte> encode_speaker_embeddings_safetensors(
    const std::vector<float> & embeddings,
    int64_t frames,
    int64_t embedding_dim,
    const std::vector<std::pair<std::string, std::string>> & metadata) {
    return encode_f32_timeline_safetensors(
        embeddings, "speaker_embeddings", frames, embedding_dim,
        "speaker embedding timeline shape mismatch", metadata);
}

std::vector<std::byte> encode_speaker_probabilities_safetensors(
    const std::vector<float> & probabilities,
    int64_t frames,
    int64_t speakers,
    const std::vector<std::pair<std::string, std::string>> & metadata) {
    return encode_f32_timeline_safetensors(
        probabilities, "speaker_probabilities", frames, speakers,
        "speaker probability timeline shape mismatch", metadata);
}

VoiceArtifact speaker_embedding_artifact(
    const std::vector<float> & embeddings,
    int64_t frames,
    int64_t embedding_dim,
    std::string source_family,
    int64_t frame_hop_samples,
    int64_t sample_rate,
    const std::vector<std::pair<std::string, std::string>> & extra_metadata) {
    std::vector<std::pair<std::string, std::string>> metadata{
        {"format_version", "1"},
        {"source_family", source_family},
        {"frames", std::to_string(frames)},
        {"embedding_dim", std::to_string(embedding_dim)},
        {"frame_hop_samples", std::to_string(frame_hop_samples)},
        {"sample_rate", std::to_string(sample_rate)}};
    append_metadata(metadata, extra_metadata);
    auto payload = encode_speaker_embeddings_safetensors(embeddings, frames, embedding_dim, metadata);
    return make_voice_artifact(
        ArtifactKind::SpeakerEmbedding, "speaker_embeddings", std::move(payload),
        {{"extension", "safetensors"},
         {"mime", "application/octet-stream"},
         {"frames", std::to_string(frames)},
         {"embedding_dim", std::to_string(embedding_dim)},
         {"frame_hop_samples", std::to_string(frame_hop_samples)},
         {"sample_rate", std::to_string(sample_rate)}});
}

VoiceArtifact speaker_probability_artifact(
    const std::vector<float> & probabilities,
    int64_t frames,
    int64_t speakers,
    std::string source_family,
    int64_t frame_hop_samples,
    int64_t sample_rate,
    const std::vector<std::pair<std::string, std::string>> & extra_metadata) {
    std::vector<std::pair<std::string, std::string>> metadata{
        {"format_version", "1"},
        {"source_family", source_family},
        {"frames", std::to_string(frames)},
        {"speakers", std::to_string(speakers)},
        {"frame_hop_samples", std::to_string(frame_hop_samples)},
        {"sample_rate", std::to_string(sample_rate)}};
    append_metadata(metadata, extra_metadata);
    auto payload = encode_speaker_probabilities_safetensors(probabilities, frames, speakers, metadata);
    return make_voice_artifact(
        ArtifactKind::DiarizationState, "speaker_probabilities", std::move(payload),
        {{"extension", "safetensors"},
         {"mime", "application/octet-stream"},
         {"frames", std::to_string(frames)},
         {"speakers", std::to_string(speakers)},
         {"frame_hop_samples", std::to_string(frame_hop_samples)},
         {"sample_rate", std::to_string(sample_rate)}});
}

}  // namespace engine::runtime
