import torch
from torch.nn.utils.rnn import pad_sequence
import numpy as np
from nemo.collections.tts.models import AudioCodecModel
from omegaconf import OmegaConf


class NanoCoder:
    def __init__(self, device_rank: int, config: OmegaConf):
        self.cfg = config.nanocodec
        model_id = self.cfg.model_id
        self.num_codebooks = self.cfg.num_codebooks
        self.nemo_codec_model = AudioCodecModel.from_pretrained(model_id).eval()
        self.device = torch.device(f"cuda:{device_rank}")
        torch.cuda.set_device(self.device)
        self.nemo_codec_model = self.nemo_codec_model.to(self.device)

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


