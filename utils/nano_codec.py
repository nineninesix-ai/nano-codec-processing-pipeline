import torch
from torch.nn.utils.rnn import pad_sequence
import numpy as np
from nemo.collections.tts.models import AudioCodecModel
from omegaconf import OmegaConf


def load_codec_model(model_id: str, device_rank: int) -> tuple[AudioCodecModel, torch.device]:
    """
    Load a NanoCodec checkpoint onto one device.

    Args:
        model_id: HuggingFace / NeMo model identifier
        device_rank: CUDA device index, or negative for CPU

    Returns:
        The model in eval mode and the device it lives on
    """
    model = AudioCodecModel.from_pretrained(model_id).eval()
    if device_rank < 0:
        device = torch.device("cpu")
    else:
        device = torch.device(f"cuda:{device_rank}")
        torch.cuda.set_device(device)
    return model.to(device), device


def pad_token_batch(tokens_batch: list[np.ndarray], num_codebooks: int)->tuple[torch.tensor]:
    """
    Pad a list of (num_codebooks, T) token arrays into a (B, C, T_max) tensor.

    Args:
        tokens_batch: Per-item codebook tokens
        num_codebooks: Expected number of codebooks

    Returns:
        Padded tokens and the true per-item frame counts
    """
    batch_len = torch.tensor([arr.shape[1] for arr in tokens_batch], dtype=torch.int64)
    max_len = int(batch_len.max().item())
    batch_padded = torch.zeros((len(tokens_batch), num_codebooks, max_len), dtype=torch.int64)
    for i, arr in enumerate(tokens_batch):
        batch_padded[i, :, :arr.shape[1]] = torch.from_numpy(arr)
    return batch_padded, batch_len


class NanoCoder:
    def __init__(self, device_rank: int, config: OmegaConf, model: AudioCodecModel = None,
                 device: torch.device = None):
        self.cfg = config.nanocodec
        model_id = self.cfg.model_id
        self.num_codebooks = self.cfg.num_codebooks
        if model is None:
            model, device = load_codec_model(model_id, device_rank)
        self.nemo_codec_model = model
        self.device = device

    def get_audio_len_batch(self, wave_batch: list[np.ndarray])->tuple[torch.tensor]:
        batch_len = torch.tensor([arr.shape[0] for arr in wave_batch], dtype=torch.int64)
        batch = [torch.from_numpy(arr) for arr in wave_batch]
        batch_padded = pad_sequence(batch, batch_first=True)
        batch_padded = batch_padded.to(dtype=torch.float32)
        return batch_padded, batch_len

    def get_codes(self, batch_padded:torch.tensor, batch_len:torch.tensor)->tuple[torch.tensor]:
        batch_padded = batch_padded.to(self.device)
        batch_len = batch_len.to(self.device)

        with torch.inference_mode():
            encoded_tokens, encoded_len = self.nemo_codec_model.encode(audio=batch_padded,
                                                                       audio_len=batch_len)
        encoded_tokens = encoded_tokens.to('cpu')
        encoded_len = encoded_len.to('cpu')
        return encoded_tokens, encoded_len

    def get_layers_dict(self, encoded_tokens_item: torch.tensor, encoded_len_item:int)->dict:

        encoded_audio = {f"nano_layer_{i+1}": encoded_tokens_item[i, :encoded_len_item].numpy()\
                                            for i in range(self.num_codebooks)}
        encoded_audio['encoded_len'] = encoded_len_item.item()
        return encoded_audio

    def __call__(self, wave_batch: list[np.ndarray])->list[dict]:
        encoded_batch = []
        batch_padded, batch_len = self.get_audio_len_batch(wave_batch)
        encoded_tokens, encoded_len = self.get_codes(batch_padded, batch_len)
        for tokens, len_ in zip(encoded_tokens, encoded_len):
            item_ = self.get_layers_dict(tokens, len_)
            encoded_batch.append(item_)

        return encoded_batch


class NanoDecoder:
    """Inverse of NanoCoder: turns codebook tokens back into waveforms."""

    def __init__(self, device_rank: int, config: OmegaConf, model: AudioCodecModel = None,
                 device: torch.device = None):
        self.cfg = config.nanocodec
        model_id = self.cfg.model_id
        self.num_codebooks = self.cfg.num_codebooks
        if model is None:
            model, device = load_codec_model(model_id, device_rank)
        self.nemo_codec_model = model
        self.device = device
        self.sample_rate = int(getattr(self.nemo_codec_model, "sample_rate", 22050))

    def get_tokens_len_batch(self, tokens_batch: list[np.ndarray])->tuple[torch.tensor]:
        """Pad a list of (num_codebooks, T) token arrays into a (B, C, T_max) tensor."""
        return pad_token_batch(tokens_batch, self.num_codebooks)

    def get_audio(self, batch_padded:torch.tensor, batch_len:torch.tensor)->tuple[torch.tensor]:
        batch_padded = batch_padded.to(self.device)
        batch_len = batch_len.to(self.device)

        with torch.inference_mode():
            decoded_audio, decoded_len = self.nemo_codec_model.decode(tokens=batch_padded,
                                                                      tokens_len=batch_len)
        decoded_audio = decoded_audio.to('cpu')
        decoded_len = decoded_len.to('cpu')
        return decoded_audio, decoded_len

    def __call__(self, tokens_batch: list[np.ndarray])->list[np.ndarray]:
        batch_padded, batch_len = self.get_tokens_len_batch(tokens_batch)
        decoded_audio, decoded_len = self.get_audio(batch_padded, batch_len)
        return [
            audio[:len_.item()].to(dtype=torch.float32).numpy()
            for audio, len_ in zip(decoded_audio, decoded_len)
        ]


class NanoCodecIO:
    """
    One codec model serving both directions, with tensors kept on the device.

    The target pipeline decodes tokens, augments the waveform and re-encodes it
    several times per batch. Loading NanoCoder and NanoDecoder separately would
    put two copies of the same checkpoint on the GPU, and moving every waveform
    to host memory between stages costs more than the augmentation itself.
    """

    def __init__(self, device_rank: int, config: OmegaConf):
        self.cfg = config.nanocodec
        self.num_codebooks = self.cfg.num_codebooks
        self.model, self.device = load_codec_model(self.cfg.model_id, device_rank)
        self.sample_rate = int(getattr(self.model, "sample_rate", 22050))
        self.samples_per_frame = int(getattr(self.model, "samples_per_frame", 1024))

    def pad_tokens(self, tokens_batch: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
        """Pad token arrays and move them to the device."""
        padded, lens = pad_token_batch(tokens_batch, self.num_codebooks)
        return padded.to(self.device), lens.to(self.device)

    def decode(self, tokens: torch.Tensor, tokens_len: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Tokens -> waveform, staying on the device.

        Returns:
            Audio of shape (B, T_audio) and per-item sample counts
        """
        with torch.inference_mode():
            audio, audio_len = self.model.decode(tokens=tokens, tokens_len=tokens_len)
        return audio, audio_len

    def encode(self, audio: torch.Tensor, audio_len: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Waveform -> tokens, staying on the device.

        Returns:
            Tokens of shape (B, C, T_frames) and per-item frame counts
        """
        with torch.inference_mode():
            tokens, tokens_len = self.model.encode(audio=audio.contiguous(), audio_len=audio_len)
        return tokens, tokens_len
