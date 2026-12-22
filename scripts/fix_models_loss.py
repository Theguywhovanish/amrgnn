import sys

with open("src/models.py", "r") as f:
    content = f.read()

# Replace the naive BCELoss initialization
old_init = """        if class_weight is not None:
            self.loss_fn = nn.BCELoss(class_weight)
        else:
            self.loss_fn = nn.BCELoss()"""

new_init = """        self.pos_weight = class_weight
        self.loss_fn = nn.BCELoss(reduction='none')"""

content = content.replace(old_init, new_init)

# Replace the naive BCELoss forward call
old_forward = "loss = self.loss_fn(y_hat[mask], data.y[mask].float())"

new_forward = """        bce_loss = self.loss_fn(y_hat[mask], data.y[mask].float())
        if hasattr(self, 'pos_weight') and self.pos_weight is not None:
            # y=1 gets pos_weight, y=0 gets 1.0
            weight = data.y[mask].float() * (self.pos_weight - 1.0) + 1.0
            loss = (bce_loss * weight).mean()
        else:
            loss = bce_loss.mean()"""

content = content.replace(old_forward, new_forward)

with open("src/models.py", "w") as f:
    f.write(content)
print("Updated src/models.py with correct class weighting!")
