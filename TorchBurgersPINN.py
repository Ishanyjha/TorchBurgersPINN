import math
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt



class MLP(nn.Module):
    def __init__(
            self, 
            in_dim=2, 
            out_dim=1, 
            hidden=64, 
            depth=4, 
            act=nn.Tanh
            ):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden), act()]
        for _ in range(depth):
            layers += [nn.Linear(hidden, hidden), act()]
        layers += [nn.Linear(hidden, out_dim)]
        self.net = nn.Sequential(*layers)


        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


class BurgersPINN:

    def __init__(self, nu=0.01 / math.pi, device=None, seed=0):
        torch.manual_seed(seed)
        np.random.seed(seed)

        self.nu = nu
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MLP(in_dim=2, out_dim=1, hidden=64, depth=4, act=nn.Tanh).to(self.device)

        self.loss_hist = {
            "total": [],
            "data": [],
            "pde": [],
        }


    @staticmethod
    def _linspace(a, b, n):
        return torch.linspace(a, b, n)

    def make_training_points(self, N_f=10000, N_bc=200, N_ic=200):

        x_f = -1 + 2 * torch.rand(N_f, 1)
        t_f = torch.rand(N_f, 1)
        X_f = torch.cat([x_f, t_f], dim=1).to(self.device)
        X_f.requires_grad_(True)

        t_bc = torch.rand(N_bc, 1)
        x_left = -torch.ones(N_bc, 1)
        x_right = torch.ones(N_bc, 1)
        X_bc_left = torch.cat([x_left, t_bc], dim=1).to(self.device)
        X_bc_right = torch.cat([x_right, t_bc], dim=1).to(self.device)

        y_bc = torch.zeros(N_bc, 1).to(self.device)


        x_ic = -1 + 2 * torch.rand(N_ic, 1)
        t_ic = torch.zeros(N_ic, 1)
        X_ic = torch.cat([x_ic, t_ic], dim=1).to(self.device)
        y_ic = (torch.exp(-x_ic**2)).to(self.device)  

        self.X_f = X_f
        self.X_bc_left = X_bc_left
        self.X_bc_right = X_bc_right
        self.y_bc = y_bc
        self.X_ic = X_ic
        self.y_ic = y_ic


    def pde_residual(self, X):

        u = self.model(X)  

        grads = torch.autograd.grad(
            outputs=u,
            inputs=X,
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True,
        )[0]  

        u_x = grads[:, 0:1]
        u_t = grads[:, 1:2]

        u_xx = torch.autograd.grad(
            outputs=u_x,
            inputs=X,
            grad_outputs=torch.ones_like(u_x),
            retain_graph=True,
            create_graph=True,
        )[0][:, 0:1]

        r = u_t + u * u_x - self.nu * u_xx
        return r


    def loss(self):
      
        u_left = self.model(self.X_bc_left)
        u_right = self.model(self.X_bc_right)
        u_ic = self.model(self.X_ic)

        loss_bc = torch.mean((u_left - self.y_bc) ** 2) + torch.mean((u_right - self.y_bc) ** 2)
        loss_ic = torch.mean((u_ic - self.y_ic) ** 2)
        loss_data = loss_bc + loss_ic

        
        r = self.pde_residual(self.X_f)
        loss_pde = torch.mean(r ** 2)

        loss_total = loss_data + loss_pde
        return loss_total, loss_data, loss_pde

    def train_adam(self, iters=5000, lr=1e-3, print_every=200):
        opt = torch.optim.Adam(self.model.parameters(), lr=lr)

        for it in range(1, iters + 1):
            opt.zero_grad()
            L, Ld, Lp = self.loss()
            L.backward()
            opt.step()

            self.loss_hist["total"].append(L.item())
            self.loss_hist["data"].append(Ld.item())
            self.loss_hist["pde"].append(Lp.item())

            if it % print_every == 0:
                print(f"[Adam] iter={it:6d} total={L.item():.3e} data={Ld.item():.3e} pde={Lp.item():.3e}")

    def train_lbfgs(self, max_iter=500, print_every=50):
        
        opt = torch.optim.LBFGS(
            self.model.parameters(),
            lr=1.0,
            max_iter=max_iter,
            max_eval=max_iter,
            history_size=50,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-10,
            tolerance_change=1e-12,
        )

        it_counter = {"k": 0}

        def closure():
            opt.zero_grad()
            L, Ld, Lp = self.loss()
            L.backward()

            
            self.loss_hist["total"].append(L.item())
            self.loss_hist["data"].append(Ld.item())
            self.loss_hist["pde"].append(Lp.item())

            it_counter["k"] += 1
            if it_counter["k"] % print_every == 0:
                print(f"[LBFGS] iter={it_counter['k']:6d} total={L.item():.3e} data={Ld.item():.3e} pde={Lp.item():.3e}")
            return L

        opt.step(closure)

 
    @torch.no_grad()
    def predict_on_grid(self, Nx=201, Nt=101):
        x = torch.linspace(-1, 1, Nx)
        t = torch.linspace(0, 1, Nt)
        X, T = torch.meshgrid(x, t, indexing="ij")
        XT = torch.stack([X.reshape(-1), T.reshape(-1)], dim=1).to(self.device)
        u = self.model(XT).reshape(Nx, Nt).detach().cpu().numpy()
        return x.cpu().numpy(), t.cpu().numpy(), u

    def residual_on_grid(self, Nx=201, Nt=101):
        
        x = torch.linspace(-1, 1, Nx)
        t = torch.linspace(0, 1, Nt)
        X, T = torch.meshgrid(x, t, indexing="ij")
        XT = torch.stack([X.reshape(-1), T.reshape(-1)], dim=1).to(self.device)
        XT.requires_grad_(True)

        r = self.pde_residual(XT).reshape(Nx, Nt).detach().cpu().numpy()
        return x.cpu().numpy(), t.cpu().numpy(), r

    def plot_results(self, Nx=201, Nt=101):
        
        plt.figure(figsize=(8, 5))
        plt.semilogy(self.loss_hist["total"], label="total")
        plt.semilogy(self.loss_hist["data"], label="data (IC+BC)")
        plt.semilogy(self.loss_hist["pde"], label="PDE residual")
        plt.xlabel("Optimization step")
        plt.ylabel("Loss (log scale)")
        plt.title("Training Loss Curves")
        plt.legend()
        plt.tight_layout()

        
        x, t, u = self.predict_on_grid(Nx=Nx, Nt=Nt)
        plt.figure(figsize=(8, 5))
        plt.imshow(
            u,
            origin="lower",
            aspect="auto",
            extent=[t.min(), t.max(), x.min(), x.max()],
        )
        plt.colorbar(label="u(x,t)")
        plt.xlabel("t")
        plt.ylabel("x")
        plt.title("PINN Prediction")
        plt.tight_layout()

        
        x, t, r = self.residual_on_grid(Nx=Nx, Nt=Nt)
        plt.figure(figsize=(8, 5))
        plt.imshow(
            np.abs(r),
            origin="lower",
            aspect="auto",
            extent=[t.min(), t.max(), x.min(), x.max()],
        )
        plt.colorbar(label="|residual|")
        plt.xlabel("t")
        plt.ylabel("x")
        plt.title("PDE Residual Magnitude")
        plt.tight_layout()

        plt.show()


def main():
    pinn = BurgersPINN(nu=0.01 / math.pi)
    pinn.make_training_points(N_f=15000, N_bc=400, N_ic=400)

    print("Device:", pinn.device)
    print("Training with Adam...")
    pinn.train_adam(iters=4000, lr=1e-3, print_every=200)

    print("Refining with LBFGS...")
    pinn.train_lbfgs(max_iter=400, print_every=50)

    print("Plotting results...")
    pinn.plot_results(Nx=201, Nt=101)


if __name__ == "__main__":
    main()
