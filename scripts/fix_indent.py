import sys

with open("src/models.py", "r") as f:
    lines = f.readlines()

new_lines = []
for line in lines:
    if "bce_loss = self.loss_fn" in line:
        new_lines.append("        bce_loss = self.loss_fn(y_hat[mask], data.y[mask].float())\n")
    elif "if hasattr(self, 'pos_weight')" in line:
        new_lines.append("        if hasattr(self, 'pos_weight') and self.pos_weight is not None:\n")
    elif "weight = data.y[mask].float()" in line:
        new_lines.append("            weight = data.y[mask].float() * (self.pos_weight - 1.0) + 1.0\n")
    elif "loss = (bce_loss * weight).mean()" in line:
        new_lines.append("            loss = (bce_loss * weight).mean()\n")
    elif "loss = bce_loss.mean()" in line:
        new_lines.append("            loss = bce_loss.mean()\n")
    else:
        new_lines.append(line)

with open("src/models.py", "w") as f:
    f.writelines(new_lines)
