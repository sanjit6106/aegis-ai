import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader


class NeuralTrainer:

    def __init__(
        self,
        model,
        device,
        learning_rate=0.001,
        batch_size=256,
        epochs=15,
        patience=3
    ):

        self.model = model.to(device)

        self.device = device

        self.batch_size = batch_size

        self.epochs = epochs

        self.patience = patience

        self.criterion = nn.MSELoss()

        self.optimizer = torch.optim.AdamW(

            self.model.parameters(),

            lr=learning_rate,

            weight_decay=1e-4
        )

    def make_loader(
        self,
        dataset,
        shuffle=False
    ):

        return DataLoader(

            dataset,

            batch_size=self.batch_size,

            shuffle=shuffle,

            num_workers=0
        )

    def run_epoch(
        self,
        loader,
        training
    ):

        self.model.train(training)

        total_loss = 0.0

        samples = 0

        with torch.set_grad_enabled(training):

            for inputs, targets in loader:

                inputs = inputs.to(self.device)

                targets = targets.to(self.device)

                if training:

                    self.optimizer.zero_grad(
                        set_to_none=True
                    )

                outputs = self.model(inputs)

                loss = self.criterion(
                    outputs,
                    targets
                )

                if not torch.isfinite(loss).item():

                    raise RuntimeError(
                        "Non-finite training loss"
                    )

                if training:

                    loss.backward()

                    torch.nn.utils.clip_grad_norm_(

                        self.model.parameters(),

                        max_norm=1.0
                    )

                    self.optimizer.step()

                batch_size = len(inputs)

                total_loss += (
                    loss.item() * batch_size
                )

                samples += batch_size

        return total_loss / samples

    def fit(
        self,
        train_dataset,
        validation_dataset
    ):

        train_loader = self.make_loader(

            train_dataset,

            shuffle=True
        )

        validation_loader = self.make_loader(

            validation_dataset,

            shuffle=False
        )

        best_loss = float("inf")

        best_state = None

        best_epoch = 0

        stale_epochs = 0

        history = []

        for epoch in range(1, self.epochs + 1):

            train_loss = self.run_epoch(

                train_loader,

                training=True
            )

            validation_loss = self.run_epoch(

                validation_loader,

                training=False
            )

            history.append({

                "epoch": epoch,

                "train_loss": train_loss,

                "validation_loss": validation_loss
            })

            print(

                f"Epoch {epoch:02d} | "

                f"Train: {train_loss:.6f} | "

                f"Validation: {validation_loss:.6f}",

                flush=True
            )

            if validation_loss < best_loss - 1e-6:

                best_loss = validation_loss

                best_epoch = epoch

                best_state = {

                    name: value.detach().cpu().clone()

                    for name, value in

                    self.model.state_dict().items()
                }

                stale_epochs = 0

            else:

                stale_epochs += 1

            if stale_epochs >= self.patience:

                print("Early stopping")

                break

        if best_state is None:

            raise RuntimeError(
                "No valid checkpoint"
            )

        self.model.load_state_dict(best_state)

        self.model.eval()

        return {

            "history": history,

            "best_epoch": best_epoch,

            "best_validation_loss": best_loss,

            "epochs_completed": len(history)
        }

    @torch.inference_mode()
    def score(self, dataset):

        loader = self.make_loader(

            dataset,

            shuffle=False
        )

        self.model.eval()

        scores = []

        for inputs, targets in loader:

            inputs = inputs.to(self.device)

            targets = targets.to(self.device)

            outputs = self.model(inputs)

            errors = (

                (outputs - targets) ** 2

            ).mean(dim=1)

            scores.append(
                errors.cpu().numpy()
            )

        return np.concatenate(scores)

    def save(self, path, metadata):

        checkpoint = {

            "model_state_dict": {

                name: value.detach().cpu()

                for name, value in

                self.model.state_dict().items()
            },

            **metadata
        }

        torch.save(checkpoint, path)
