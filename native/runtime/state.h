// A training run's state between two steps, in the directory layout flashrt_train/train_state.py reads and writes
// ("flashrt_train.state/1"): the trained parameters, the optimizer's state of each and the step count, the bytes back
// to back in state.rank<r>.bin and what they are (kind, parameter, byte range, offset, CRC-32) in state.rank<r>.json.
// A run saved here resumes in the Python binding and the reverse, on the same bits.
//
// Everything goes through the C ABI (frt_trainer_read_param_bytes, frt_trainer_read_state and their writes) and one
// host buffer, a range at a time.
#pragma once

#include <cstdint>
#include <string>

#include "api/flashrt_train.h"
#include "runtime/json.h"

namespace flashrt_train {
namespace runtime {

uint32_t crc32(const void* data, size_t nbytes, uint32_t crc = 0);  // zlib's

// Writes what the trainer holds as rank `rank`'s files of `directory` (rank 0's carry the parameters); `extra` goes
// into the metadata as given. Each file is written under a temporary name and renamed when complete.
void save_state(frt_trainer* trainer, const std::string& directory, const Json& extra, int rank = 0, int world = 1);

// Restores the state in `directory` into a trainer built as the saving run's was that has not stepped; every range is
// checked against its CRC. Returns the metadata's `extra`. The state must fit the trainer; that is checked before
// anything is written.
Json load_state(frt_trainer* trainer, const std::string& directory);

// CRC-32 of the trained parameters' bytes in parameter order: what two runs of one arithmetic agree on.
uint32_t parameters_crc(frt_trainer* trainer);

// The trainer's parameters as a safetensors file, every one under its name in the dtype the trainer holds it in.
void write_weights(frt_trainer* trainer, const std::string& path);

}  // namespace runtime
}  // namespace flashrt_train
