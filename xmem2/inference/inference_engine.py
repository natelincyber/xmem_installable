import torch
import torch.nn.functional as F
from dataclasses import replace
from xmem2.model.network import XMem
from xmem2.inference.inference_core import InferenceCore
from xmem2.inference.data.mask_mapper import MaskMapper

class XMem2InferenceEngine:
    def __init__(self, model_path, config):
        """
        Initialize the in-memory XMem2 engine.

        Args:
            model_path (str): Path to the XMem2 model weights.
            config (dict): VIDEO_INFERENCE_CONFIG dictionary.
        """
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # Load network
        self.network = XMem(config, model_path).to(self.device).eval()
        self.network.load_weights(torch.load(model_path), init_as_zero_if_needed=True)

        # Core processor (keeps memory)
        self.processor = InferenceCore(self.network, config=config)
        self.mapper = MaskMapper()

        torch.autograd.set_grad_enabled(False)

    def add_annotation(self, rgb_np, mask_np):
        """
        Add an annotated frame to permanent memory.

        Args:
            rgb_np (np.ndarray): HxWx3 uint8 image
            mask_np (np.ndarray): HxW uint8 mask
        """
        rgb = torch.from_numpy(rgb_np).permute(2,0,1).float().to(self.device) / 255.

        msk, labels = self.mapper.convert_mask(mask_np, exhaustive=True)
        msk = torch.tensor(msk).to(self.device)

        self.processor.set_all_labels(list(self.mapper.remappings.values()))
        self.processor.put_to_permanent_memory(rgb, msk)

    def infer(self, rgb_np):
        """
        Predict mask for a new frame.

        Args:
            rgb_np (np.ndarray): HxWx3 uint8 image

        Returns:
            out_mask (np.ndarray): HxW uint8 predicted mask
        """
        rgb = torch.from_numpy(rgb_np).permute(2,0,1).float().to(self.device) / 255.

        with torch.amp.autocast(device_type=self.device, enabled=True):
            prob = self.processor.step(rgb, msk=None, labels=None)

        out_mask = torch.argmax(prob, dim=0).detach().cpu().numpy().astype('uint8')
        return out_mask

    def add_and_infer(self, rgb_np, mask_np):
        """
        Optionally add a new annotated frame and immediately predict the mask for it.
        """
        self.add_annotation(rgb_np, mask_np)
        return self.infer(rgb_np)
