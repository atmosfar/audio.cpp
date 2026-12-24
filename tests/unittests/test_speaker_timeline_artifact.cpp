#include "engine/framework/runtime/speaker_timeline_artifact.h"

#include "engine/framework/io/safetensors.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace engine::runtime;

void require(bool condition, const std::string & message) {
    if (!condition) throw std::runtime_error(message);
}

// True when the call threw invalid_argument. A serializer that wrote a short tensor would pass
// every read-back check below, so the refusals are what guard the shape.
template <typename Call>
bool refused(Call && call) {
    try {
        call();
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}

// Writes the bytes to a temp file and returns what the framework reader parsed. An artifact holds
// these same bytes, so this is the read the file really gets.
engine::io::SafeTensorIndex read_back(const std::vector<std::byte> & bytes, const std::string & stem) {
    const auto path = std::filesystem::temp_directory_path() / (stem + ".safetensors");
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    auto index = engine::io::load_safetensors_index(path);
    std::filesystem::remove(path);
    return index;
}

std::vector<float> ramp(size_t count) {
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) values[i] = static_cast<float>(i) * 0.001F - 0.25F;
    return values;
}

// Lookup that names what it asked for. unordered_map::at reports neither key nor file, so a wrong
// tensor name would arrive as a stack trace about a standard library header.
engine::io::SafeTensorInfo tensor_named(const engine::io::SafeTensorIndex & index, const std::string & name) {
    const auto found = index.tensors.find(name);
    require(found != index.tensors.end(), "no tensor named '" + name + "' in the written artifact");
    return found->second;
}

std::string metadata_named(const engine::io::SafeTensorIndex & index, const std::string & name) {
    const auto found = index.metadata.find(name);
    require(found != index.metadata.end(), "no metadata entry named '" + name + "'");
    return found->second;
}

void test_embedding_round_trip() {
    const int64_t frames = 7;
    const int64_t embedding_dim = 512;
    const auto embeddings = ramp(static_cast<size_t>(frames * embedding_dim));
    const auto bytes = encode_speaker_embeddings_safetensors(
        embeddings, frames, embedding_dim,
        {{"format_version", "1"}, {"source_family", "nemotron_3_diar"}, {"latency_profile", "very_high"}});

    const auto index = read_back(bytes, "speaker_timeline_embeddings_round_trip");
    require(index.header_bytes % 8 == 0, "header is not 8-byte aligned");
    require(metadata_named(index, "source_family") == "nemotron_3_diar", "source_family metadata");
    const auto tensor = tensor_named(index, "speaker_embeddings");
    require(tensor.dtype == "F32", "embedding tensor dtype is not F32");
    require(tensor.shape == std::vector<int64_t>{frames, embedding_dim}, "embedding tensor shape changed");
    require(tensor.data_end - tensor.data_begin == embeddings.size() * sizeof(float), "embedding size changed");

    std::vector<float> read(embeddings.size());
    std::memcpy(read.data(), bytes.data() + index.header_bytes + tensor.data_begin, read.size() * sizeof(float));
    require(read == embeddings, "embedding data mismatch");
}

void test_probability_round_trip() {
    const int64_t frames = 5;
    const int64_t speakers = 8;
    const auto probabilities = ramp(static_cast<size_t>(frames * speakers));
    const auto bytes = encode_speaker_probabilities_safetensors(
        probabilities, frames, speakers, {{"format_version", "1"}, {"latency_profile", "asr_la13"}});

    const auto index = read_back(bytes, "speaker_timeline_probabilities_round_trip");
    require(index.header_bytes % 8 == 0, "header is not 8-byte aligned");
    require(metadata_named(index, "latency_profile") == "asr_la13", "metadata mismatch");
    const auto tensor = tensor_named(index, "speaker_probabilities");
    require(tensor.dtype == "F32", "probability tensor dtype is not F32");
    require(tensor.shape == std::vector<int64_t>{frames, speakers}, "probability tensor shape changed");
    require(tensor.data_end - tensor.data_begin == probabilities.size() * sizeof(float), "probability size changed");

    std::vector<float> read(probabilities.size());
    std::memcpy(read.data(), bytes.data() + index.header_bytes + tensor.data_begin, read.size() * sizeof(float));
    require(read == probabilities, "probability data mismatch");
}

// Both timelines share one serialization body, so what matters is that they keep their own
// names. Swap the two names in the shared helper and this check fails.
void test_the_two_timelines_keep_their_own_names() {
    const auto probabilities = encode_speaker_probabilities_safetensors(ramp(6), 3, 2, {});
    const auto embeddings = encode_speaker_embeddings_safetensors(ramp(6), 3, 2, {});
    const auto probability_index = read_back(probabilities, "speaker_timeline_names_probabilities");
    const auto embedding_index = read_back(embeddings, "speaker_timeline_names_embeddings");
    require(probability_index.tensors.count("speaker_probabilities") == 1, "probabilities lost their name");
    require(embedding_index.tensors.count("speaker_embeddings") == 1, "embeddings lost their name");
    require(probability_index.tensors.count("speaker_embeddings") == 0, "probabilities borrowed the other name");
    require(embedding_index.tensors.count("speaker_probabilities") == 0, "embeddings borrowed the other name");
    require(tensor_named(probability_index, "speaker_probabilities").shape == std::vector<int64_t>{3, 2},
        "the shared body changed the probability shape");
    require(tensor_named(embedding_index, "speaker_embeddings").shape == std::vector<int64_t>{3, 2},
        "the shared body changed the embedding shape");
}

void test_shape_mismatches_are_refused() {
    require(refused([&] { (void) encode_speaker_embeddings_safetensors(ramp(4 * 8 - 1), 4, 8, {}); }),
        "a short embedding timeline must be refused");
    require(refused([&] { (void) encode_speaker_embeddings_safetensors(ramp(8), 0, 8, {}); }),
        "zero frames with a non-empty timeline must be refused");
    require(refused([&] { (void) encode_speaker_embeddings_safetensors(ramp(8), 1, 0, {}); }),
        "a zero embedding dimension must be refused");
    require(refused([&] { (void) encode_speaker_probabilities_safetensors(ramp(5), 3, 2, {}); }),
        "a short probability timeline must be refused");
}

void test_refusal_wording() {
    std::string embedding_message;
    require(refused([&] {
        try {
            (void) encode_speaker_embeddings_safetensors(ramp(5), 3, 2, {});
        } catch (const std::invalid_argument & error) {
            embedding_message = error.what();
            throw;
        }
    }), "a short embedding timeline must be refused");
    require(embedding_message == "speaker embedding timeline shape mismatch",
        "embedding wording changed: " + embedding_message);

    std::string probability_message;
    require(refused([&] {
        try {
            (void) encode_speaker_probabilities_safetensors(ramp(5), 3, 2, {});
        } catch (const std::invalid_argument & error) {
            probability_message = error.what();
            throw;
        }
    }), "a short probability timeline must be refused");
    require(probability_message == "speaker probability timeline shape mismatch",
        "probability wording changed: " + probability_message);
}

void test_artifact_builders() {
    const auto embedding = speaker_embedding_artifact(
        ramp(6), 3, 2, "sortformer_diar_v2", 128, 16000);
    require(embedding.kind == ArtifactKind::SpeakerEmbedding, "embedding artifact kind");
    require(embedding.id == "speaker_embeddings", "embedding artifact id");
    require(embedding.meta.at("embedding_dim") == "2", "embedding artifact meta");
    require(embedding.meta.at("frame_hop_samples") == "128", "embedding artifact hop");
    const auto embedding_index = read_back(embedding.payload, "speaker_timeline_embedding_artifact");
    require(metadata_named(embedding_index, "source_family") == "sortformer_diar_v2", "embedding source_family");
    require(metadata_named(embedding_index, "sample_rate") == "16000", "embedding sample_rate");

    const auto probability = speaker_probability_artifact(
        ramp(6), 3, 2, "nemotron_3_diar", 160, 16000,
        {{"latency_profile", "very_high"}, {"format_version", "9"}});
    require(probability.kind == ArtifactKind::DiarizationState, "probability artifact kind");
    require(probability.id == "speaker_probabilities", "probability artifact id");
    require(probability.meta.at("speakers") == "2", "probability artifact meta");
    const auto probability_index = read_back(probability.payload, "speaker_timeline_probability_artifact");
    require(metadata_named(probability_index, "latency_profile") == "very_high", "probability extra metadata");
    require(metadata_named(probability_index, "format_version") == "1", "extra metadata must not override the standard value");
}

void test_option_readers() {
    require(!wants_speaker_embeddings({}), "absent embedding option must not request");
    require(wants_speaker_embeddings({{"return_speaker_embeddings", "true"}}), "true embedding option");
    require(!wants_speaker_embeddings({{"return_speaker_embeddings", "false"}}), "false embedding option");
    require(!wants_frame_probabilities({}), "absent probability option must not request");
    require(wants_frame_probabilities({{"return_frame_probabilities", "true"}}), "true probability option");
}

}  // namespace

int main() {
    try {
        test_embedding_round_trip();
        test_probability_round_trip();
        test_the_two_timelines_keep_their_own_names();
        test_shape_mismatches_are_refused();
        test_refusal_wording();
        test_artifact_builders();
        test_option_readers();
    } catch (const std::exception & error) {
        std::cerr << "speaker_timeline_artifact_test failed: " << error.what() << "\n";
        return 1;
    }
    std::cout << "speaker_timeline_artifact_test passed\n";
    return 0;
}
