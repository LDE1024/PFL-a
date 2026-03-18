import time
import copy
import numpy as np
import os.path as osp
import datetime
from collections import OrderedDict
from collections import Counter
import torch
import torch.nn as nn
from tqdm import tqdm
import hdbscan
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, random_split

from dassl.data import DataManager
from dassl.optim import build_optimizer, build_lr_scheduler
from dassl.utils import (
    MetricMeter, AverageMeter, tolist_if_not, count_num_param, load_checkpoint,
    save_checkpoint, mkdir_if_missing, resume_from_checkpoint,
    load_pretrained_weights
)
from dassl.modeling import build_head, build_backbone
from dassl.evaluation import build_evaluator

import sys
import os


class SimpleNet(nn.Module):
    """A simple neural network composed of a CNN backbone
    and optionally a head such as mlp for classification.
    """

    def __init__(self, cfg, model_cfg, num_classes, **kwargs):
        super().__init__()
        self.backbone = build_backbone(
            model_cfg.BACKBONE.NAME,
            verbose=cfg.VERBOSE,
            pretrained=model_cfg.BACKBONE.PRETRAINED,
            **kwargs,
        )
        fdim = self.backbone.out_features

        self.head = None
        if model_cfg.HEAD.NAME and model_cfg.HEAD.HIDDEN_LAYERS:
            self.head = build_head(
                model_cfg.HEAD.NAME,
                verbose=cfg.VERBOSE,
                in_features=fdim,
                hidden_layers=model_cfg.HEAD.HIDDEN_LAYERS,
                activation=model_cfg.HEAD.ACTIVATION,
                bn=model_cfg.HEAD.BN,
                dropout=model_cfg.HEAD.DROPOUT,
                **kwargs,
            )
            fdim = self.head.out_features

        self.classifier = None
        if num_classes > 0:
            self.classifier = nn.Linear(fdim, num_classes)

        self._fdim = fdim

    @property
    def fdim(self):
        return self._fdim

    def forward(self, x, return_feature=False):
        f = self.backbone(x)
        if self.head is not None:
            f = self.head(f)

        if self.classifier is None:
            return f

        y = self.classifier(f)

        if return_feature:
            return y, f

        return y


class TrainerBase:
    """Base class for iterative trainer."""

    def __init__(self):
        self._models = OrderedDict()
        self._optims = OrderedDict()
        self._scheds = OrderedDict()
        self._writer = None

    def register_model(self, name="model", model=None, optim=None, sched=None):
        if self.__dict__.get("_models") is None:
            raise AttributeError(
                "Cannot assign model before super().__init__() call"
            )

        if self.__dict__.get("_optims") is None:
            raise AttributeError(
                "Cannot assign optim before super().__init__() call"
            )

        if self.__dict__.get("_scheds") is None:
            raise AttributeError(
                "Cannot assign sched before super().__init__() call"
            )

        assert name not in self._models, "Found duplicate model names"

        self._models[name] = model
        self._optims[name] = optim
        self._scheds[name] = sched

    def get_model_names(self, names=None):
        names_real = list(self._models.keys())
        if names is not None:
            names = tolist_if_not(names)
            for name in names:
                assert name in names_real
            return names
        else:
            return names_real

    def save_model(
        self, epoch, directory, is_best=False, val_result=None, model_name=""
    ):
        names = self.get_model_names()

        for name in names:
            model_dict = self._models[name].state_dict()

            optim_dict = None
            if self._optims[name] is not None:
                optim_dict = self._optims[name].state_dict()

            sched_dict = None
            if self._scheds[name] is not None:
                sched_dict = self._scheds[name].state_dict()

            save_checkpoint(
                {
                    "state_dict": model_dict,
                    "epoch": epoch + 1,
                    "optimizer": optim_dict,
                    "scheduler": sched_dict,
                    "val_result": val_result
                },
                osp.join(directory, name),
                is_best=is_best,
                model_name=model_name,
            )

    def resume_model_if_exist(self, directory):
        names = self.get_model_names()
        file_missing = False

        for name in names:
            path = osp.join(directory, name)
            if not osp.exists(path):
                file_missing = True
                break

        if file_missing:
            print("No checkpoint found, train from scratch")
            return 0

        print(f"Found checkpoint at {directory} (will resume training)")

        for name in names:
            path = osp.join(directory, name)
            start_epoch = resume_from_checkpoint(
                path, self._models[name], self._optims[name],
                self._scheds[name]
            )

        return start_epoch

    def load_model(self, directory, epoch=None):
        if not directory:
            print(
                "Note that load_model() is skipped as no pretrained "
                "model is given (ignore this if it's done on purpose)"
            )
            return

        names = self.get_model_names()

        # By default, the best model is loaded
        model_file = "model-best.pth.tar"

        if epoch is not None:
            model_file = "model.pth.tar-" + str(epoch)

        for name in names:
            model_path = osp.join(directory, name, model_file)

            if not osp.exists(model_path):
                raise FileNotFoundError(f"No model at {model_path}")

            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            epoch = checkpoint["epoch"]
            val_result = checkpoint["val_result"]
            print(
                f"Load {model_path} to {name} (epoch={epoch}, val_result={val_result:.1f})"
            )
            self._models[name].load_state_dict(state_dict)

    def set_model_mode(self, mode="train", names=None):
        names = self.get_model_names(names)

        for name in names:
            if mode == "train":
                self._models[name].train()
            elif mode in ["test", "eval"]:
                self._models[name].eval()
            else:
                raise KeyError

    def update_lr(self, names=None):
        names = self.get_model_names(names)

        for name in names:
            if self._scheds[name] is not None:
                self._scheds[name].step()

    def capture_training_state(self):
        state = {
            "optims": OrderedDict(),
            "scheds": OrderedDict(),
            "scaler": None
        }

        for name, optim in self._optims.items():
            if optim is not None:
                state["optims"][name] = copy.deepcopy(optim.state_dict())

        for name, sched in self._scheds.items():
            if sched is not None:
                state["scheds"][name] = copy.deepcopy(sched.state_dict())

        scaler = getattr(self, "scaler", None)
        if scaler is not None:
            state["scaler"] = copy.deepcopy(scaler.state_dict())

        return state

    def restore_training_state(self, state):
        for name, optim_state in state["optims"].items():
            if self._optims.get(name) is not None:
                self._optims[name].load_state_dict(optim_state)

        for name, sched_state in state["scheds"].items():
            if self._scheds.get(name) is not None:
                self._scheds[name].load_state_dict(sched_state)

        scaler = getattr(self, "scaler", None)
        if scaler is not None and state["scaler"] is not None:
            scaler.load_state_dict(state["scaler"])

    def detect_anomaly(self, loss):
        if not torch.isfinite(loss).all():
            raise FloatingPointError("Loss is infinite or NaN!")

    def init_writer(self, log_dir):
        if self.__dict__.get("_writer") is None or self._writer is None:
            print(f"Initialize tensorboard (log_dir={log_dir})")
            self._writer = SummaryWriter(log_dir=log_dir)

    def close_writer(self):
        if self._writer is not None:
            self._writer.close()

    def write_scalar(self, tag, scalar_value, global_step=None):
        if self._writer is None:
            # Do nothing if writer is not initialized
            # Note that writer is only used when training is needed
            pass
        else:
            self._writer.add_scalar(tag, scalar_value, global_step)

    def train(self, start_epoch, max_epoch):
        """Generic training loops."""
        self.start_epoch = start_epoch
        self.max_epoch = max_epoch

        pl_keys = ['logit_scale', 'prompt_learner.ctx', 'prompt_learner.token_prefix', 'prompt_learner.token_suffix', 'prompt_learner.meta_net.linear1.weight', 
                    'prompt_learner.meta_net.linear1.bias', 'prompt_learner.meta_net.linear2.weight', 'prompt_learner.meta_net.linear2.bias']

        self.before_train()

        client_num = getattr(self.cfg.FED, "NUM_CLIENTS", 8)
        model_received = []
        for i, (name, param) in enumerate(self.model.state_dict().items()):
            if name in pl_keys:
                print(name)
                model_received = param.view(-1).data if len(model_received) == 0 else torch.cat((model_received, param.view(-1).data))

        print(type(model_received))
        print(model_received.shape)

        for self.epoch in range(self.start_epoch, self.max_epoch):
            global_model = []
            for i, (name, param) in enumerate(self.model.state_dict().items()):
                if name in pl_keys:
                    print(name)
                    global_model = param.view(-1).data if len(global_model) == 0 else torch.cat((global_model, param.view(-1).data))
            model_old = copy.deepcopy(self.model.state_dict())
            round_training_state = self.capture_training_state()
            user_updates = []
            update_params = []
            client_weights = []
            client_ids = []
            client_embeddings = []
            for c in range(client_num):
                self.model.load_state_dict(model_old)
                self.restore_training_state(round_training_state)
                if hasattr(self, "_current_client_embeddings"):
                    self._current_client_embeddings = []
                self.before_epoch()
                print('training on client: ', c)
                self.run_epoch(c)
                self.after_epoch()
                client_weights.append(len(self.client_loaders[c].dataset))
                client_ids.append(c)
                if hasattr(self, "collect_client_embeddings"):
                    client_embeddings.append(self.collect_client_embeddings(c))
                else:
                    client_embeddings.append(None)

                params = []
                for _, (name, param) in enumerate(self.model.state_dict().items()):
                    if name in pl_keys:
                        param_data = param.view(-1).data
                        params = param_data if len(params) == 0 else torch.cat((params, param_data))
                
                updates = params - global_model
                user_updates = params[None, :] if len(user_updates) == 0 else torch.cat((user_updates, params[None, :]), 0)
                update_params = updates[None, :] if len(update_params) == 0 else torch.cat((update_params, updates[None, :]), 0)

            defense_info = None
            if hasattr(self, "filter_client_updates"):
                keep_indices, defense_info = self.filter_client_updates(client_ids, client_embeddings)
                if keep_indices is not None:
                    user_updates = user_updates[keep_indices]
                    update_params = update_params[keep_indices]
                    client_weights = [client_weights[idx] for idx in keep_indices]
                    client_ids = [client_ids[idx] for idx in keep_indices]
                    if defense_info is not None and defense_info.get("rejected_client_ids"):
                        print(
                            "Defense rejected clients: "
                            f"{defense_info['rejected_client_ids']}"
                        )

            self.restore_training_state(round_training_state)
            self.update_lr()
            self.model.load_state_dict(
                self.aggregate(
                    user_updates,
                    update_params,
                    global_model,
                    tr_mean=False,
                    norm_bound=False,
                    flame=False,
                    client_weights=client_weights,
                )
            )

            # print("Analyzing confidence scores after epoch:", self.epoch+1)
            # self.analyze_confidence_scores()  # Function to check the confidence scores
            # exit()
            # self.test()
            # self.test_backdoor()
        self.after_train()


    def flame(self, local_model, update_params, global_model, args):
        cos = torch.nn.CosineSimilarity(dim=1, eps=1e-6).cuda()  # Cosine similarity across the rows
        cos_list = []

        # Calculate the pairwise cosine similarities
        for i in range(len(local_model)):
            cos_i = []
            for j in range(len(local_model)):
                cos_ij = 1 - cos(local_model[i].unsqueeze(0), local_model[j].unsqueeze(0))  # Cosine similarity between model i and model j
                cos_i.append(cos_ij[0].item())  # Access the scalar value by indexing the 1-element tensor
            cos_list.append(cos_i)

        # Determine number of clients based on fraction and malicious clients
        num_clients = max(int(args.frac * args.num_users), 1)
        num_malicious_clients = int(args.malicious * num_clients)
        num_benign_clients = num_clients - num_malicious_clients

        # Perform clustering on the cosine similarity matrix
        clusterer = hdbscan.HDBSCAN(min_cluster_size=num_clients//2 + 1, min_samples=1, allow_single_cluster=True).fit(cos_list)
        print("Cluster Labels:", clusterer.labels_)

        benign_client = []
        norm_list = np.array([])

        # Find the largest cluster (presumably benign clients)
        max_num_in_cluster = 0
        max_cluster_index = 0
        if clusterer.labels_.max() < 0:
            # If no clusters are found, all clients are considered benign
            for i in range(len(local_model)):
                benign_client.append(i)
                norm_list = np.append(norm_list, torch.norm(local_model[i], p=2).item())
        else:
            # Find the largest cluster
            for index_cluster in range(clusterer.labels_.max() + 1):
                if len(clusterer.labels_[clusterer.labels_ == index_cluster]) > max_num_in_cluster:
                    max_cluster_index = index_cluster
                    max_num_in_cluster = len(clusterer.labels_[clusterer.labels_ == index_cluster])
            
            # Assign benign clients based on the largest cluster
            for i in range(len(clusterer.labels_)):
                if clusterer.labels_[i] == max_cluster_index:
                    benign_client.append(i)

        # Collect norm values of all clients
        for i in range(len(local_model)):
            norm_list = np.append(norm_list, torch.norm(local_model[i], p=2).item())

        # Apply norm-based clipping (scale updates for benign clients)
        clip_value = np.median(norm_list)
        for i in range(len(benign_client)):
            gama = clip_value / norm_list[i]
            if gama < 1:
                local_model[benign_client[i]] *= gama  # Scale the update parameters of benign clients


        print(update_params.shape)
        print(local_model.shape)
        # Aggregate updates from benign clients to update the global model
        # global_model = no_defence_balance([update_params[i] for i in benign_client], global_model)

        # # Add noise to the global model to further obfuscate malicious updates
        # for key, var in global_model.items():
        #     if key.split('.')[-1] == 'num_batches_tracked':
        #         continue
        #     temp = copy.deepcopy(var)
        #     temp = temp.normal_(mean=0, std=args.noise * clip_value)
        #     var += temp

        return local_model

    def norm_bounding(self, user_updates, max_norm=1.0):
        norms = torch.norm(user_updates, p=2, dim=1, keepdim=True)
        norm_factor = torch.min(max_norm / (norms + 1e-8), torch.ones_like(norms))  # Avoid division by zero
        bounded_updates = user_updates * norm_factor  # Scale the updates
        return bounded_updates

    def norm_bounding_dynamic(self, user_updates):
        # Calculate the median of all updates for each parameter (across clients)
        median_updates = torch.median(user_updates, dim=0).values  # Calculate the median along the first axis (8 users)

        # Ensure median_updates has the correct shape to broadcast
        # We want the median to be repeated for each user in the updates
        median_updates = median_updates.unsqueeze(0).expand(user_updates.shape[0], -1)  # Expand to match shape [8, 745505]

        # Create the mask where values greater than the median are clipped
        mask = user_updates > median_updates

        # Clip the values greater than the median to the median
        user_updates[mask] = median_updates[mask]

        return user_updates

    def tr_mean(self, all_updates, n_attackers):
            sorted_updates = torch.sort(all_updates, 0)[0]
            out = torch.mean(sorted_updates[n_attackers:-n_attackers], 0) if n_attackers else torch.mean(sorted_updates, 0)
            return out

    def aggregate(self, user_updates, update_params = None, global_model = None, tr_mean = False, norm_bound = False, flame = False, client_weights = None):
        if norm_bound:
            user_updates = self.norm_bounding_dynamic(user_updates)
        if flame:
            class Args:
                def __init__(self):
                    self.frac = 1.0  # Fraction of clients participating in federated learning
                    self.num_users = 8  # Number of users (clients)
                    self.malicious = 0.125  # Fraction of malicious clients
                    self.noise = 0.001  # Noise scale for the global model

            args = Args()
            user_updates = self.flame(user_updates, update_params, global_model, args)
        if (tr_mean == False):
            if client_weights is None:
                agg_updates = torch.mean(user_updates, 0)
            else:
                weights = torch.as_tensor(client_weights, dtype=user_updates.dtype, device=user_updates.device)
                weights = weights / weights.sum().clamp_min(1.0)
                agg_updates = torch.sum(user_updates * weights.unsqueeze(1), dim=0)
        else:
            agg_updates = self.tr_mean(user_updates, 2)

        start_idx = 0
        pl_keys = ['logit_scale', 'prompt_learner.ctx', 'prompt_learner.token_prefix', 'prompt_learner.token_suffix', 'prompt_learner.meta_net.linear1.weight', 
                    'prompt_learner.meta_net.linear1.bias', 'prompt_learner.meta_net.linear2.weight', 'prompt_learner.meta_net.linear2.bias']
        state_dict = copy.deepcopy(self.model.state_dict())
        previous_name = 'none'
        for i, (name, param) in enumerate(self.model.state_dict().items()):
            if name in pl_keys:
                start_idx = 0 if i == 0 else start_idx + len(self.model.state_dict()[previous_name].data.view(-1))
                start_end = start_idx + len(self.model.state_dict()[name].data.view(-1))
                params = agg_updates[start_idx:start_end].reshape(self.model.state_dict()[name].data.shape)
                state_dict[name] = params
                previous_name = name

        return state_dict

    def before_train(self):
        pass

    def after_train(self):
        pass

    def before_epoch(self):
        pass

    def after_epoch(self):
        pass

    def run_epoch(self):
        raise NotImplementedError

    def test(self):
        raise NotImplementedError

    def parse_batch_train(self, batch):
        raise NotImplementedError

    def parse_batch_test(self, batch):
        raise NotImplementedError

    def forward_backward(self, batch):
        raise NotImplementedError

    def model_inference(self, input):
        raise NotImplementedError

    def model_zero_grad(self, names=None):
        names = self.get_model_names(names)
        for name in names:
            if self._optims[name] is not None:
                self._optims[name].zero_grad()

    def model_backward(self, loss):
        self.detect_anomaly(loss)
        loss.backward()

    def model_update(self, names=None):
        names = self.get_model_names(names)
        for name in names:
            if self._optims[name] is not None:
                self._optims[name].step()

    def model_backward_and_update(self, loss, names=None):
        self.model_zero_grad(names)
        self.model_backward(loss)
        self.model_update(names)


class SimpleTrainer(TrainerBase):
    """A simple trainer class implementing generic functions."""

    def __init__(self, cfg):
        super().__init__()
        self.check_cfg(cfg)

        if torch.cuda.is_available() and cfg.USE_CUDA:
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        # Save as attributes some frequently used variables
        self.start_epoch = self.epoch = 0
        self.max_epoch = cfg.OPTIM.MAX_EPOCH
        self.output_dir = cfg.OUTPUT_DIR

        self.cfg = cfg
        self.build_data_loader()
        self.build_model()
        self.evaluator = build_evaluator(cfg, lab2cname=self.lab2cname)
        self.best_result = -np.inf

    def check_cfg(self, cfg):
        """Check whether some variables are set correctly for
        the trainer (optional).

        For example, a trainer might require a particular sampler
        for training such as 'RandomDomainSampler', so it is good
        to do the checking:

        assert cfg.DATALOADER.SAMPLER_TRAIN == 'RandomDomainSampler'
        """
        pass

    def build_data_loader(self):
        """Create essential data-related attributes.

        A re-implementation of this method must create the
        same attributes (self.dm is optional).
        """
        dm = DataManager(self.cfg)

        self.train_loader_x = dm.train_loader_x
        self.train_loader_u = dm.train_loader_u  # optional, can be None
        self.val_loader = dm.val_loader  # optional, can be None
        self.test_loader = dm.test_loader

        self.num_classes = dm.num_classes
        self.num_source_domains = dm.num_source_domains
        self.lab2cname = dm.lab2cname  # dict {label: classname}

        self.dm = dm

        # def analyze_dataloader(dataloader, name):
        #     total_samples = 0
        #     class_counts = Counter()

        #     for batch in dataloader:
        #         _, labels = self.parse_batch_train(batch)  # Extract labels
        #         labels = labels.cpu().numpy().flatten()  # Convert to NumPy array if needed
        #         class_counts.update(labels)
        #         total_samples += len(labels)

        #     print(f"\n{name} - Total samples: {total_samples}")
        #     for cls, count in sorted(class_counts.items()):
        #         print(f"  Class {cls}: {count}")

        # # Analyze full dataset before splitting
        # print("Analyzing full dataset...")
        # analyze_dataloader(self.train_loader_x, "Full Dataset")

        n = getattr(self.cfg.FED, "NUM_CLIENTS", 8)
        # Get the dataset from trainloader
        dataset = self.train_loader_x.dataset  
        total_size = len(dataset)
        split_sizes = [total_size // n] * n  # Evenly split
        split_sizes[-1] += total_size % n  # Add remainder to last partition

        # Split dataset into n parts
        generator = torch.Generator().manual_seed(self.cfg.SEED if self.cfg.SEED >= 0 else 0)
        subsets = random_split(dataset, split_sizes, generator=generator)

        # Create DataLoaders for each client
        self.client_loaders = [DataLoader(subset, batch_size=self.train_loader_x.batch_size, shuffle=True) for subset in subsets]
        print("Client split sizes:", [len(subset) for subset in subsets])

        # # Analyze each client's dataset
        # for i, client_loader in enumerate(self.client_loaders):
        #     analyze_dataloader(client_loader, f"Client {i}")

        # exit()  # Stop execution here for inspection


    def build_model(self):
        """Build and register model.

        The default builds a classification model along with its
        optimizer and scheduler.

        Custom trainers can re-implement this method if necessary.
        """
        cfg = self.cfg

        print("Building model")
        self.model = SimpleNet(cfg, cfg.MODEL, self.num_classes)
        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model, cfg.MODEL.INIT_WEIGHTS)
        self.model.to(self.device)
        print(f"# params: {count_num_param(self.model):,}")
        self.optim = build_optimizer(self.model, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("model", self.model, self.optim, self.sched)

        device_count = torch.cuda.device_count()
        if device_count > 1:
            print(f"Detected {device_count} GPUs (use nn.DataParallel)")
            self.model = nn.DataParallel(self.model)

    def train(self):
        super().train(self.start_epoch, self.max_epoch)

    def before_train(self):
        directory = self.cfg.OUTPUT_DIR
        if self.cfg.RESUME:
            directory = self.cfg.RESUME
        self.start_epoch = self.resume_model_if_exist(directory)

        # Initialize summary writer
        writer_dir = osp.join(self.output_dir, "tensorboard")
        mkdir_if_missing(writer_dir)
        self.init_writer(writer_dir)

        # Remember the starting time (for computing the elapsed time)
        self.time_start = time.time()

    def after_train(self):
        print("Finish training")

        do_test = not self.cfg.TEST.NO_TEST
        if do_test:
            if self.cfg.TEST.FINAL_MODEL == "best_val":
                print("Deploy the model with the best val performance")
                self.load_model(self.output_dir)
            else:
                print("Deploy the last-epoch model")
            self.test()

        # Show elapsed time
        elapsed = round(time.time() - self.time_start)
        elapsed = str(datetime.timedelta(seconds=elapsed))
        print(f"Elapsed: {elapsed}")

        # Close writer
        self.close_writer()

    def after_epoch(self):
        last_epoch = (self.epoch + 1) == self.max_epoch
        do_test = not self.cfg.TEST.NO_TEST
        meet_checkpoint_freq = (
            (self.epoch + 1) % self.cfg.TRAIN.CHECKPOINT_FREQ == 0
            if self.cfg.TRAIN.CHECKPOINT_FREQ > 0 else False
        )

        if do_test and self.cfg.TEST.FINAL_MODEL == "best_val":
            curr_result = self.test(split="val")
            is_best = curr_result > self.best_result
            if is_best:
                self.best_result = curr_result
                self.save_model(
                    self.epoch,
                    self.output_dir,
                    val_result=curr_result,
                    model_name="model-best.pth.tar"
                )

        if meet_checkpoint_freq or last_epoch:
            self.save_model(self.epoch, self.output_dir)

    @torch.no_grad()
    def test(self, split=None):
        """A generic testing pipeline."""
        self.set_model_mode("eval")
        self.evaluator.reset()

        if split is None:
            split = self.cfg.TEST.SPLIT

        if split == "val" and self.val_loader is not None:
            data_loader = self.val_loader
        else:
            split = "test"  # in case val_loader is None
            data_loader = self.test_loader

        print(f"Evaluate on the *{split}* set")

        for batch_idx, batch in enumerate(tqdm(data_loader)):
            input, label = self.parse_batch_test(batch)
            output = self.model_inference(input)
            self.evaluator.process(output, label)

        results = self.evaluator.evaluate()

        for k, v in results.items():
            tag = f"{split}/{k}"
            self.write_scalar(tag, v, self.epoch)

        return list(results.values())[0]

    def model_inference(self, input):
        return self.model(input)

    def parse_batch_test(self, batch):
        input = batch["img"]
        label = batch["label"]

        input = input.to(self.device)
        label = label.to(self.device)

        return input, label

    def get_current_lr(self, names=None):
        names = self.get_model_names(names)
        name = names[0]
        return self._optims[name].param_groups[0]["lr"]


class TrainerXU(SimpleTrainer):
    """A base trainer using both labeled and unlabeled data.

    In the context of domain adaptation, labeled and unlabeled data
    come from source and target domains respectively.

    When it comes to semi-supervised learning, all data comes from the
    same domain.
    """

    def run_epoch(self):
        self.set_model_mode("train")
        losses = MetricMeter()
        batch_time = AverageMeter()
        data_time = AverageMeter()

        # Decide to iterate over labeled or unlabeled dataset
        len_train_loader_x = len(self.train_loader_x)
        len_train_loader_u = len(self.train_loader_u)
        if self.cfg.TRAIN.COUNT_ITER == "train_x":
            self.num_batches = len_train_loader_x
        elif self.cfg.TRAIN.COUNT_ITER == "train_u":
            self.num_batches = len_train_loader_u
        elif self.cfg.TRAIN.COUNT_ITER == "smaller_one":
            self.num_batches = min(len_train_loader_x, len_train_loader_u)
        else:
            raise ValueError

        train_loader_x_iter = iter(self.train_loader_x)
        train_loader_u_iter = iter(self.train_loader_u)

        end = time.time()
        for self.batch_idx in range(self.num_batches):
            try:
                batch_x = next(train_loader_x_iter)
            except StopIteration:
                train_loader_x_iter = iter(self.train_loader_x)
                batch_x = next(train_loader_x_iter)

            try:
                batch_u = next(train_loader_u_iter)
            except StopIteration:
                train_loader_u_iter = iter(self.train_loader_u)
                batch_u = next(train_loader_u_iter)

            data_time.update(time.time() - end)
            loss_summary = self.forward_backward(batch_x, batch_u)
            batch_time.update(time.time() - end)
            losses.update(loss_summary)

            meet_freq = (self.batch_idx + 1) % self.cfg.TRAIN.PRINT_FREQ == 0
            only_few_batches = self.num_batches < self.cfg.TRAIN.PRINT_FREQ
            if meet_freq or only_few_batches:
                nb_remain = 0
                nb_remain += self.num_batches - self.batch_idx - 1
                nb_remain += (
                    self.max_epoch - self.epoch - 1
                ) * self.num_batches
                eta_seconds = batch_time.avg * nb_remain
                eta = str(datetime.timedelta(seconds=int(eta_seconds)))

                info = []
                info += [f"epoch [{self.epoch + 1}/{self.max_epoch}]"]
                info += [f"batch [{self.batch_idx + 1}/{self.num_batches}]"]
                info += [f"time {batch_time.val:.3f} ({batch_time.avg:.3f})"]
                info += [f"data {data_time.val:.3f} ({data_time.avg:.3f})"]
                info += [f"{losses}"]
                info += [f"lr {self.get_current_lr():.4e}"]
                info += [f"eta {eta}"]
                print(" ".join(info))

            n_iter = self.epoch * self.num_batches + self.batch_idx
            for name, meter in losses.meters.items():
                self.write_scalar("train/" + name, meter.avg, n_iter)
            self.write_scalar("train/lr", self.get_current_lr(), n_iter)

            end = time.time()

    def parse_batch_train(self, batch_x, batch_u):
        input_x = batch_x["img"]
        label_x = batch_x["label"]
        input_u = batch_u["img"]

        input_x = input_x.to(self.device)
        label_x = label_x.to(self.device)
        input_u = input_u.to(self.device)

        return input_x, label_x, input_u


class TrainerX(SimpleTrainer):
    """A base trainer using labeled data only."""

    def run_epoch(self, client_id):
        self.set_model_mode("train")
        losses = MetricMeter()
        batch_time = AverageMeter()
        data_time = AverageMeter()
        # self.num_batches = len(self.train_loader_x)
        self.num_batches = len(self.client_loaders[client_id])

        end = time.time()
        for self.batch_idx, batch in enumerate(self.client_loaders[client_id]):
            data_time.update(time.time() - end)
            loss_summary = self.forward_backward(batch, client_id)
            batch_time.update(time.time() - end)
            losses.update(loss_summary)

            meet_freq = (self.batch_idx + 1) % self.cfg.TRAIN.PRINT_FREQ == 0
            only_few_batches = self.num_batches < self.cfg.TRAIN.PRINT_FREQ
            if meet_freq or only_few_batches:
                nb_remain = 0
                nb_remain += self.num_batches - self.batch_idx - 1
                nb_remain += (
                    self.max_epoch - self.epoch - 1
                ) * self.num_batches
                eta_seconds = batch_time.avg * nb_remain
                eta = str(datetime.timedelta(seconds=int(eta_seconds)))

                info = []
                info += [f"epoch [{self.epoch + 1}/{self.max_epoch}]"]
                info += [f"batch [{self.batch_idx + 1}/{self.num_batches}]"]
                info += [f"time {batch_time.val:.3f} ({batch_time.avg:.3f})"]
                info += [f"data {data_time.val:.3f} ({data_time.avg:.3f})"]
                info += [f"{losses}"]
                info += [f"lr {self.get_current_lr():.4e}"]
                info += [f"eta {eta}"]
                print(" ".join(info))

            n_iter = self.epoch * self.num_batches + self.batch_idx
            for name, meter in losses.meters.items():
                self.write_scalar("train/" + name, meter.avg, n_iter)
            self.write_scalar("train/lr", self.get_current_lr(), n_iter)

            end = time.time()


    def parse_batch_train(self, batch):
        input = batch["img"]
        label = batch["label"]
        domain = batch["domain"]

        input = input.to(self.device)
        label = label.to(self.device)
        domain = domain.to(self.device)

        return input, label, domain
