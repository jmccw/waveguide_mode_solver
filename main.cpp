// Jordan Walsh, Integrated Photonics
// jordan.walsh@tyndall.ie
//
// Linux:
// g++-16 -O2 -std=c++17 main.cpp -I/usr/include/eigen3 -Ispectra/include -fopenmp -o main
//
// macOS:
// g++-16 -O2 -std=c++17 main.cpp -I/opt/homebrew/include/eigen3 -Ispectra/include -fopenmp -o main
//
// Semivectorial finite-difference mode solver
// Ref: Kawano & Kitoh, "Introduction to Optical Waveguide Analysis", Ch. 4,
//      Eqs. (4.99)-(4.105).

#include <algorithm>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Sparse>
#include <Spectra/GenEigsRealShiftSolver.h>
#include <Spectra/MatOp/SparseGenRealShiftSolve.h>

#include "wg_solver.h"



// ---------------------------------------------------------------------------
// Structure parameters (square core waveguide - unrelated to rib WG)
// ---------------------------------------------------------------------------
static const double core_index = 3.5;
static const double clad_index = 3.1693;   // InP cladding
static const double core_size  = 0.4e-6;   // full core width (x and y)
static const double block_size = 3.4e-6;   // full computational window

// misc. constants
const double n_SiO2 = 1.444;
const double n_air = 1.0;


struct EpiProfile {
    std::vector<double> profile_y;
    std::vector<double> profile_n;
    std::vector<int> profile_is_active;
	std::vector<std::vector<int>> active_map;   // active_map[p][q] in [0,1], same grid as epsilon_r

    EpiProfile(std::vector<double> y_in,
               std::vector<double> n_in,
               std::vector<int>    profile_is_active_in)
        : profile_y(std::move(y_in)),
          profile_n(std::move(n_in)),
          profile_is_active(std::move(profile_is_active_in))
    {
        if (profile_y.size() != profile_n.size() ||
            profile_y.size() != profile_is_active.size())
            throw std::runtime_error("Mismatched vector sizes for input profiles.");
        if (profile_y.size() < 2)
            throw std::runtime_error("Profile must contain at least two points.");
        if (!std::is_sorted(profile_y.begin(), profile_y.end()))
            throw std::runtime_error("Profile coordinates must be sorted in ascending order.");
    }
};

class wg_simulation {
	
	private:
	
		std::vector<double> profile_y;
		std::vector<double> profile_n;
		std::vector<int> profile_is_active;
		
		std::vector<std::vector<double>> spatial_pos;
		std::vector<std::vector<double>> epsilon_r;
		std::vector<std::vector<int>> active_map;
		
		std::vector<std::string> string_mode_type = {"E_TE_", "E_TM_", "H_TE_", "H_TM_"};
		std::string file_name_profile_n = "refractive_index_profile.dat"; // By default
		
		std::vector<ModeResult> computed_modes = std::vector<ModeResult>(4);
									// [0] = E_TE, [1] = E_TM, [2] = H_TE, [3] = H_TM
		
		double dx = 100e-9;
		double dy = 5e-9;
		double lambda = 1550e-9;
		double k_0    = 2.0 * M_PI / lambda;
		double air_thickness = 0.0; // default 0.0, determined from profile read in.

		// Misc. solver parameters (ignore)
		const int num_modes = 10;	// number of modes to solve for.
		const int ncv       = 30;   // > num_modes (+1), <= matrix dimension
		int M_x = 0; // initialised to zero
		int M_y = 0; 
		int N_p;
		int N_q;
		int M;
		double sigma = 0.0, sigma_offset = 0.05;
		
		// For variable y_mesh
		double dy_coarse   = 200e-9; //0.2um  far-field y spacing; dy is the fine (active) spacing
		double taper_sigma = 0.5e-6; //0.5um  Gaussian length of the fine -> coarse transition [m]
		bool variable_y_mesh = false;
		std::vector<double> dy_cell;     // cell height per y node (integration weights)
		
		bool write_files_out = true;
		bool write_to_console = true;
		
		bool profile_n_initialised = false;
		bool mesh_initilised = false; // false by default.
			// user should define a mesh type.
			
		void mesh_initialisation(bool state) {
			if(state == true) {
				N_p = M_x - 2;
				N_q = M_y - 2;
				M   = N_p * N_q;
				mesh_initilised = true;
			} else mesh_initilised = false;
		}
		
		auto index_of(int p, int q) { return (p - 1) * N_q + (q - 1); }
		auto is_unknown(int p, int q) {
			return p >= 1 && p <= M_x - 2 && q >= 1 && q <= M_y - 2;
		}
		
		std::vector<double> build_y_edges(double y_min, double y_max,
        const std::vector<std::pair<double,double>>& active) const
		{
			auto spacing = [&](double yy) {
				double d = std::numeric_limits<double>::max();
				for (const auto& iv : active) {
					if (yy >= iv.first && yy <= iv.second) { d = 0.0; break; }
					d = std::min(d, yy < iv.first ? iv.first - yy : yy - iv.second);
				}
				const double g = std::exp(-0.5 * (d / taper_sigma) * (d / taper_sigma));
				return dy_coarse + (dy - dy_coarse) * g;
			};

			std::vector<double> edges{y_min};
			double e = y_min;
			while (e < y_max) {
				double h = spacing(e);
				h = spacing(e + 0.5 * h);          // midpoint correction
				e += h;
				edges.push_back(e);
			}
			// Rescale so the last edge lands exactly on y_max (shrinks cells by < h_coarse/L).
			const double scale = (y_max - y_min) / (edges.back() - y_min);
			for (double& v : edges) v = y_min + (v - y_min) * scale;
			return edges;
		}
				
		Eigen::SparseMatrix<double> assemble_matrix(int mode_type) {
			
			if (write_to_console == true)
				std::cout << "Matrix size: " << M << " x " << M << "\n(dx=" << dx*1e6 
						  << "um dy=" << dy*1e6 << "um)" << std::endl;

			switch(mode_type)
			{
				// E_TE
				case 0:{

					// ---- assemble A  (A E = (beta/k0)^2 E = n_eff^2 E) --------------------
					// Eq. (4.99) in normalised coordinates x_bar = k0*x, so k0^2 -> 1 and
					// the eigenvalue is n_eff^2.

					std::vector<Eigen::Triplet<double>> triplets;
					triplets.reserve(5 * static_cast<size_t>(M));

					for (int p = 1; p <= M_x - 2; ++p) {
						for (int q = 1; q <= M_y - 2; ++q) {

							// Spacings, Eqs. (4.56)-(4.59): w = x_p - x_{p-1}, e = x_{p+1} - x_p,
							// n = y_q - y_{q-1}, s = y_{q+1} - y_q  (normalised by 1/k0).
							const double w = k_0 * std::abs(spatial_pos[0][p]     - spatial_pos[0][p - 1]);
							const double e = k_0 * std::abs(spatial_pos[0][p + 1] - spatial_pos[0][p]);
							const double n = k_0 * std::abs(spatial_pos[1][q]     - spatial_pos[1][q - 1]);
							const double s = k_0 * std::abs(spatial_pos[1][q + 1] - spatial_pos[1][q]);

							const double eps   = epsilon_r[p][q];
							const double eps_w = epsilon_r[p - 1][q];
							const double eps_e = epsilon_r[p + 1][q];

							// Eqs. (4.100)-(4.105)
							const double alpha_w = 2.0 / (w * (e + w)) * (2.0 * eps_w) / (eps + eps_w);
							const double alpha_e = 2.0 / (e * (e + w)) * (2.0 * eps_e) / (eps + eps_e);
							const double alpha_n = 2.0 / (n * (n + s));
							const double alpha_s = 2.0 / (s * (n + s));

							const double alpha_x = -4.0 / (e * w) + alpha_e + alpha_w;   // (4.104)
							const double alpha_y = -alpha_n - alpha_s;                   // (4.105)

							const int r = index_of(p, q);

							triplets.emplace_back(r, r, alpha_x + alpha_y + eps);   // k0^2*eps -> eps

							// Couplings to neighbours; neighbours on the Dirichlet boundary
							// are zero and are simply dropped.
							if (is_unknown(p - 1, q)) triplets.emplace_back(r, index_of(p - 1, q), alpha_w);
							if (is_unknown(p + 1, q)) triplets.emplace_back(r, index_of(p + 1, q), alpha_e);
							if (is_unknown(p, q - 1)) triplets.emplace_back(r, index_of(p, q - 1), alpha_n);
							if (is_unknown(p, q + 1)) triplets.emplace_back(r, index_of(p, q + 1), alpha_s);
						}
					}

					Eigen::SparseMatrix<double> A(M, M);
					A.setFromTriplets(triplets.begin(), triplets.end());
					A.makeCompressed();

					return A;
				}
				
				// E_TM
				case 1:{
					// ---- assemble A  (A E = (beta/k0)^2 E = n_eff^2 E) --------------------
					// Eq. (4.133) in normalised coordinates x_bar = k0*x, so k0^2 -> 1 and
					// the eigenvalue is n_eff^2.
					std::vector<Eigen::Triplet<double>> triplets;
					triplets.reserve(5 * static_cast<size_t>(M));

					for (int p = 1; p <= M_x - 2; ++p) {
						for (int q = 1; q <= M_y - 2; ++q) {

							// Spacings, Eqs. (4.56)-(4.59): w = x_p - x_{p-1}, e = x_{p+1} - x_p,
							// n = y_q - y_{q-1}, s = y_{q+1} - y_q  (normalised by 1/k0).
							const double w = k_0 * std::abs(spatial_pos[0][p]     - spatial_pos[0][p - 1]);
							const double e = k_0 * std::abs(spatial_pos[0][p + 1] - spatial_pos[0][p]);
							const double n = k_0 * std::abs(spatial_pos[1][q]     - spatial_pos[1][q - 1]);
							const double s = k_0 * std::abs(spatial_pos[1][q + 1] - spatial_pos[1][q]);

							const double eps   = epsilon_r[p][q];
							const double eps_n = epsilon_r[p][q - 1];
							const double eps_s = epsilon_r[p][q + 1];

							// Eqs. (4.134)-(4.139). Note the permittivity weighting sits on the
							// y-neighbours (n, s), the opposite of the quasi-TE case.
							const double alpha_w = 2.0 / (w * (e + w));
							const double alpha_e = 2.0 / (e * (e + w));
							const double alpha_n = 2.0 / (n * (n + s)) * (2.0 * eps_n) / (eps + eps_n);
							const double alpha_s = 2.0 / (s * (n + s)) * (2.0 * eps_s) / (eps + eps_s);

							const double alpha_x = -alpha_e - alpha_w;                   // (4.138)
							const double alpha_y = -4.0 / (n * s) + alpha_n + alpha_s;   // (4.139)

							const int r = index_of(p, q);

							triplets.emplace_back(r, r, alpha_x + alpha_y + eps);   // k0^2*eps -> eps

							// Couplings to neighbours; neighbours on the Dirichlet boundary
							// are zero and are simply dropped.
							if (is_unknown(p - 1, q)) triplets.emplace_back(r, index_of(p - 1, q), alpha_w);
							if (is_unknown(p + 1, q)) triplets.emplace_back(r, index_of(p + 1, q), alpha_e);
							if (is_unknown(p, q - 1)) triplets.emplace_back(r, index_of(p, q - 1), alpha_n);
							if (is_unknown(p, q + 1)) triplets.emplace_back(r, index_of(p, q + 1), alpha_s);
						}
					}


					Eigen::SparseMatrix<double> A(M, M);
					A.setFromTriplets(triplets.begin(), triplets.end());
					A.makeCompressed();
					
					return A;
				}
				
				// H_TE
				case 2:{
					// ---- assemble A  (A E = (beta/k0)^2 E = n_eff^2 E) --------------------
					// Eq. (4.123) in normalised coordinates x_bar = k0*x, so k0^2 -> 1 and
					// the eigenvalue is n_eff^2.
					std::vector<Eigen::Triplet<double>> triplets;
					triplets.reserve(5 * static_cast<size_t>(M));

					for (int p = 1; p <= M_x - 2; ++p) {
						for (int q = 1; q <= M_y - 2; ++q) {

							// Spacings, Eqs. (4.56)-(4.59): w = x_p - x_{p-1}, e = x_{p+1} - x_p,
							// n = y_q - y_{q-1}, s = y_{q+1} - y_q  (normalised by 1/k0).
							const double w = k_0 * std::abs(spatial_pos[0][p]     - spatial_pos[0][p - 1]);
							const double e = k_0 * std::abs(spatial_pos[0][p + 1] - spatial_pos[0][p]);
							const double n = k_0 * std::abs(spatial_pos[1][q]     - spatial_pos[1][q - 1]);
							const double s = k_0 * std::abs(spatial_pos[1][q + 1] - spatial_pos[1][q]);

							const double eps   = epsilon_r[p][q];
							const double eps_w = epsilon_r[p - 1][q];
							const double eps_e = epsilon_r[p + 1][q];

							// Eqs. (4.124)-(4.129): weighting on the x-neighbours (w, e),
							// plain Laplacian in y.
							const double alpha_w = 2.0 / (w * (e + w)) * (2.0 * eps) / (eps + eps_w);
							const double alpha_e = 2.0 / (e * (e + w)) * (2.0 * eps) / (eps + eps_e);
							const double alpha_n = 2.0 / (n * (n + s));
							const double alpha_s = 2.0 / (s * (n + s));

							const double alpha_x = -alpha_e - alpha_w;   // (4.128)
							const double alpha_y = -alpha_n - alpha_s;   // (4.129)

							const int r = index_of(p, q);

							triplets.emplace_back(r, r, alpha_x + alpha_y + eps);   // k0^2*eps -> eps

							// Couplings to neighbours; neighbours on the Dirichlet boundary
							// are zero and are simply dropped.
							if (is_unknown(p - 1, q)) triplets.emplace_back(r, index_of(p - 1, q), alpha_w);
							if (is_unknown(p + 1, q)) triplets.emplace_back(r, index_of(p + 1, q), alpha_e);
							if (is_unknown(p, q - 1)) triplets.emplace_back(r, index_of(p, q - 1), alpha_n);
							if (is_unknown(p, q + 1)) triplets.emplace_back(r, index_of(p, q + 1), alpha_s);
						}
					}

					Eigen::SparseMatrix<double> A(M, M);
					A.setFromTriplets(triplets.begin(), triplets.end());
					A.makeCompressed();
					
					return A;
				}
				
				// H_TM
				case 3:{
					// ---- assemble A  (A E = (beta/k0)^2 E = n_eff^2 E) --------------------
					// Eq. (4.123) with x <-> y, in normalised coordinates x_bar = k0*x, so k0^2 -> 1 and
					// the eigenvalue is n_eff^2.
					std::vector<Eigen::Triplet<double>> triplets;
					triplets.reserve(5 * static_cast<size_t>(M));

					for (int p = 1; p <= M_x - 2; ++p) {
						for (int q = 1; q <= M_y - 2; ++q) {

							// Spacings, Eqs. (4.56)-(4.59): w = x_p - x_{p-1}, e = x_{p+1} - x_p,
							// n = y_q - y_{q-1}, s = y_{q+1} - y_q  (normalised by 1/k0).
							const double w = k_0 * std::abs(spatial_pos[0][p]     - spatial_pos[0][p - 1]);
							const double e = k_0 * std::abs(spatial_pos[0][p + 1] - spatial_pos[0][p]);
							const double n = k_0 * std::abs(spatial_pos[1][q]     - spatial_pos[1][q - 1]);
							const double s = k_0 * std::abs(spatial_pos[1][q + 1] - spatial_pos[1][q]);

							const double eps   = epsilon_r[p][q];
							const double eps_n = epsilon_r[p][q - 1];
							const double eps_s = epsilon_r[p][q + 1];

							// (4.124)-(4.129) with x <-> y, Eq. (4.141): weighting on the
							// y-neighbours (n, s), plain Laplacian in x.
							const double alpha_w = 2.0 / (w * (e + w));
							const double alpha_e = 2.0 / (e * (e + w));
							const double alpha_n = 2.0 / (n * (n + s)) * (2.0 * eps) / (eps + eps_n);
							const double alpha_s = 2.0 / (s * (n + s)) * (2.0 * eps) / (eps + eps_s);

							const double alpha_x = -alpha_e - alpha_w;
							const double alpha_y = -alpha_n - alpha_s;

							const int r = index_of(p, q);

							triplets.emplace_back(r, r, alpha_x + alpha_y + eps);   // k0^2*eps -> eps

							// Couplings to neighbours; neighbours on the Dirichlet boundary
							// are zero and are simply dropped.
							if (is_unknown(p - 1, q)) triplets.emplace_back(r, index_of(p - 1, q), alpha_w);
							if (is_unknown(p + 1, q)) triplets.emplace_back(r, index_of(p + 1, q), alpha_e);
							if (is_unknown(p, q - 1)) triplets.emplace_back(r, index_of(p, q - 1), alpha_n);
							if (is_unknown(p, q + 1)) triplets.emplace_back(r, index_of(p, q + 1), alpha_s);
						}
					}

					Eigen::SparseMatrix<double> A(M, M);
					A.setFromTriplets(triplets.begin(), triplets.end());
					A.makeCompressed();
					
					return A;
				}

				default:
					throw std::invalid_argument("assemble_matrix: unknown mode_type");
			}
		}


		void solve_arbitrary_mode(int mode_type) 
		{			
			if(this->mesh_initilised != true){
				throw std::runtime_error("Simulation mesh not initialised.\n");
				return;
			}

			Eigen::SparseMatrix<double> A = assemble_matrix(mode_type); 

			// ---- shift-invert eigen solve -----------------------------------------
			// Eigenvalues closest to sigma are returned. sigma just above n_core^2
			// targets the highest-index (fundamental) modes.
			
			Spectra::SparseGenRealShiftSolve<double> op(A);
			Spectra::GenEigsRealShiftSolver<Spectra::SparseGenRealShiftSolve<double>>
				eigs(op, num_modes, ncv, this->sigma);

			eigs.init();
			eigs.compute(Spectra::SortRule::LargestMagn);   // largest 1/(lambda - sigma)
			
			//if(write_to_console == true)
			if (eigs.info() != Spectra::CompInfo::Successful) {
				std::cerr << "Eigen solve did not converge ("
						   << " of " << num_modes
						  << " converged). Try increasing ncv.\n";
				return;
			}

			Eigen::VectorXcd eigenvalues = eigs.eigenvalues();
			Eigen::MatrixXcd V           = eigs.eigenvectors();

			// Sort by n_eff^2 descending
			std::vector<std::pair<double, int>> order;
			for (int i = 0; i < eigenvalues.size(); ++i)
				order.emplace_back(eigenvalues[i].real(), i);
			std::sort(order.begin(), order.end(),
					  [](const auto& a, const auto& b) { return a.first > b.first; });
			
			double n_max = *std::max_element(profile_n.begin(), profile_n.end());
			std::cout << std::fixed << std::setprecision(6);
			for (size_t m = 0; m < order.size(); ++m) {
				const double neff2 = order[m].first;
				const double neff  = (neff2 > 0.0) ? std::sqrt(neff2) : 0.0;
				const bool guided  = (neff > profile_n[profile_n.size()-1] && neff < n_max);
				//~ std::cout << "profile_y[]=" << profile_n[profile_n.size()-1] << "std::sqrt(sigma)=" << std::sqrt(sigma) << std::endl;
				if(write_to_console == true) 
					std::cout << "Mode " << string_mode_type[mode_type] << m + 1 << ": n_eff^2 = " << neff2
						  << "  n_eff = " << neff
						  << (guided ? "  (guided)" : "  (not guided / box mode)") << '\n';
			} // FIXME: The logic here still does not work for identifying guided modes.
			
			// Add to ModeResult struct.
			this->computed_modes[mode_type] = ModeResult {eigenvalues, V, order};

			// ---- export -----------------------------------------------------------
			// Files: x[um] y[um] Re(E) Im(E) |E|^2, normalised to max |E| = 1.
			// Eigenvectors are real up to a global phase; rotate so the peak is real.
			
			if(write_files_out == true) {
				for (size_t m = 0; m < order.size(); ++m) {
					const int col = order[m].second;

					int peak = 0;
					V.col(col).cwiseAbs().maxCoeff(&peak);
					const std::complex<double> phase = V(peak, col);
					const double max_E = std::abs(phase);

					std::ofstream file(string_mode_type[mode_type] + std::to_string(m + 1) + ".dat");
					file << std::setprecision(10);

					for (int p = 0; p < M_x; ++p) {
						for (int q = 0; q < M_y; ++q) {
							std::complex<double> E(0.0, 0.0);   // zero on Dirichlet boundary
							if (is_unknown(p, q) && max_E > 0.0)
								E = V(index_of(p, q), col) / phase;   // peak -> +1

							file << spatial_pos[0][p] * 1e6 << " "
								 << spatial_pos[1][q] * 1e6 << " "
								 << E.real() << " " << E.imag() << " "
								 << std::norm(E) << "\n";
						}
						file << "\n";
					}
				}
			}
		}
		
					
	public:

		double etch_depth; 
		double wg_width; 
		double window_width; 
		double dielectric_thickness;
		
		void set_dx(double dx_in) { mesh_initialisation(false); this->dx = dx_in; }
		void set_dy(double dy_in) { mesh_initialisation(false); this->dy = dy_in; }
		
		void set_variable_y_mesh(double dy_fine_in, double dy_coarse_in, double taper_sigma_in) {
			mesh_initialisation(false);
			this->dy = dy_fine_in;
			this->dy_coarse = dy_coarse_in;
			this->taper_sigma = taper_sigma_in;
			this->variable_y_mesh = true;
		}
		
		void set_propagation_wavelength(double lambda_in) 
		{
			this->lambda = lambda_in;
			this->k_0    = 2.0 * M_PI / lambda_in;
			// mesh_initialisation(false);
		}
		
		void set_file_name_refractive_index_profile(std::string filename_in) {
			this->file_name_profile_n = filename_in;
		}
		
		int get_M_x() const 
		{
			//~ if (M_x == 0) throw std::logic_error("M_x not initialised");
			return M_x;
		}
		
		int get_M_y() const 
		{
			//~ if (M_y == 0) throw std::logic_error("M_y not initialised");
			return M_y;
		}
		
		void initialise_refractive_index_profile() {
			
			// ---------------------------------------------------------
			// Read refractive-index profile: z [m], n
			// Here the profile coordinate is interpreted as vertical y.
			// ---------------------------------------------------------
			
			std::vector<double> profile_y;
			std::vector<double> profile_n;
			// Case: read in from file.
			
			std::ifstream profile_file(file_name_profile_n);
			if (!profile_file) {
				throw std::runtime_error(
					"Cannot open " + this->file_name_profile_n);
			}

			std::string line;
			int i = 0;
			int idx_air_end = 0;
			while (std::getline(profile_file, line)) {
				if (line.empty() || line[0] == '#')
					continue;

				std::istringstream iss(line);
				double y, n;

				if (iss >> y >> n) {
					profile_y.push_back(y);
					profile_n.push_back(n);
					
					if(n >= 1.01 && idx_air_end == 0) idx_air_end = i;

					//~ std::cout << "y=" << y << " n=" << n << std::endl; 
				}
				i++;
			}
						
			this->air_thickness = std::abs(profile_y[0] - profile_y[idx_air_end]); // 1.5e-6 in example file.

			this->profile_y = profile_y;
			this->profile_n = profile_n;
			
			// empty active profile for non-read in profiles.
			this->profile_is_active.assign(profile_y.size(), 0);

			auto it = std::max_element(profile_n.begin(), profile_n.end());   // looking for max n value
			double max_val_n = *it;
			this->sigma = max_val_n*max_val_n + sigma_offset; // This is the matrix shift for efficient solving of fundamental modes.
			std::cout << "sigma=" << this->sigma << " max_val_n=" << max_val_n << std::endl;
			
			mesh_initialisation(false);
			this->profile_n_initialised = true;
		}
		
		void initialise_refractive_index_profile(EpiProfile input) {
			
			// ---------------------------------------------------------
			// Read refractive-index profile: z [m], n
			// Here the profile coordinate is interpreted as vertical y.
			// ---------------------------------------------------------

			// Case: read in from memory (to be written)

			const std::vector<double>& profile_y = input.profile_y;
			const std::vector<double>& profile_n = input.profile_n;

			// First point that is no longer air (n >= 1.01).
			auto idx = std::find_if(profile_n.begin(), profile_n.end(),
								   [](double n) { return n >= 1.01; });

			if (idx == profile_n.end())
				throw std::runtime_error("Profile contains no material layer (n >= 1.01).");

			const size_t idx_air_end = std::distance(profile_n.begin(), idx);

			this->air_thickness = std::abs(profile_y[0] - profile_y[idx_air_end]);   // 1.5e-6 in example fil

			this->profile_y = profile_y;
			this->profile_n = profile_n;
			this->profile_is_active = input.profile_is_active;

			auto it = std::max_element(profile_n.begin(), profile_n.end());   // looking for max n value
			double max_val_n = *it;
			this->sigma = max_val_n*max_val_n + sigma_offset; // This is the matrix shift for efficient solving of fundamental modes.
			std::cout << "sigma=" << this->sigma << " max_val_n=" << max_val_n << std::endl;
			
			mesh_initialisation(false);
			this->profile_n_initialised = true;
		}
		
		// Cell-centred mesh: node p sits at x = -L/2 + (p + 0.5)*dx, dx = L/M.
		// Cell edges are at -L/2 + k*dx, so the core edge (+/- core_size/2) must be
		void initialise_rib_WG(
			double etch_depth_in, 
			double wg_width_in, 
			double window_width_in, 
			double dielectric_thickness_in)
		{
			this->etch_depth = etch_depth_in;
			this->wg_width = wg_width_in;
			this->window_width = window_width_in;
			this->dielectric_thickness = dielectric_thickness_in;
			
			// May need a check to see what mode the prgram is operating in.
			if(this->profile_n_initialised == false) initialise_refractive_index_profile();

			if(write_to_console == true) std:: cout << "air_thickness=" << air_thickness*1e6 << "um"<< std::endl;

			if (profile_y.size() < 2) {
				throw std::runtime_error(
					"Refractive-index profile must contain at least two points.");
			}

			if (!std::is_sorted(profile_y.begin(), profile_y.end())) {
				throw std::runtime_error(
					"Profile coordinates must be sorted in ascending order.");
			}
			
			const double block_size_x = window_width_in;
			const double block_size_y = std::abs(profile_y.front() - profile_y.back());

			this->M_x = static_cast<int>(std::round(block_size_x / dx));
			// M_y is set below, once the y mesh exists

			std::vector<std::vector<double>> spatial_pos(2);
			std::vector<std::vector<double>> epsilon_r;      // sized later
			
			//~ const double dx = block_size_x / M_x;
			//~ const double dy = block_size_y / M_y;

			// Centre the profile vertically so its midpoint is y = 0.
			const double profile_mid =
				0.5 * (profile_y.front() + profile_y.back());

			for (double& y : profile_y)
				y -= profile_mid;

			// Linear interpolation of n(y).
			//~ auto interpolate_n = [&](double y) -> double {
				//~ if (y <= profile_y.front())
					//~ return profile_n.front();

				//~ if (y >= profile_y.back())
					//~ return profile_n.back();

				//~ auto it = std::upper_bound(
					//~ profile_y.begin(), profile_y.end(), y);

				//~ const std::size_t i =
					//~ static_cast<std::size_t>(it - profile_y.begin() - 1);

				//~ const double t =
					//~ (y - profile_y[i]) /
					//~ (profile_y[i + 1] - profile_y[i]);

				//~ return profile_n[i] +
					//~ t * (profile_n[i + 1] - profile_n[i]);
			//~ };

			// Linear interpolation of any per-node profile onto y.
			auto interpolate = [&](const auto& values, double y) -> double {
				if (y <= profile_y.front()) return values.front();
				if (y >= profile_y.back())  return values.back();

				auto it = std::upper_bound(profile_y.begin(), profile_y.end(), y);
				const std::size_t i = static_cast<std::size_t>(it - profile_y.begin() - 1);

				const double t = (y - profile_y[i]) / (profile_y[i + 1] - profile_y[i]);
				return values[i] + t * (values[i + 1] - values[i]);
			};

			// ---------------------------------------------------------
			// Mesh coordinates: cell-centred
			// ---------------------------------------------------------
			std::vector<double> x(M_x);
			for (int p = 0; p < M_x; ++p)
				x[p] = -block_size_x / 2.0 + (p + 0.5) * dx;

			if (profile_is_active.size() != profile_y.size())      // e.g. file-read path
				profile_is_active.assign(profile_y.size(), 0);

			// Active intervals from the (centred) profile: a segment is active if both ends are.
			std::vector<std::pair<double,double>> active;
			for (size_t i = 0; i + 1 < profile_y.size(); ++i) {
				if (profile_is_active[i] && profile_is_active[i + 1] && profile_y[i + 1] > profile_y[i]) {
					if (!active.empty() && profile_y[i] <= active.back().second + 1e-12)
						active.back().second = profile_y[i + 1];
					else
						active.push_back({profile_y[i], profile_y[i + 1]});
				}
			}

			const double y_top = profile_y.front();    // top edge of the window
			std::vector<double> y;

			if (variable_y_mesh && !active.empty()) {
				if (dy_coarse < dy || taper_sigma <= 0.0)
					throw std::invalid_argument("Need dy_coarse >= dy and taper_sigma > 0.");

				const auto edges = build_y_edges(y_top, profile_y.back(), active);
				y.resize(edges.size() - 1);
				dy_cell.resize(y.size());
				for (size_t q = 0; q < y.size(); ++q) {
					y[q]       = 0.5 * (edges[q] + edges[q + 1]);
					dy_cell[q] = edges[q + 1] - edges[q];
				}
			} else {
				const int Ny = static_cast<int>(std::round(block_size_y / dy));
				y.resize(Ny);
				dy_cell.assign(Ny, dy);
				for (int q = 0; q < Ny; ++q) y[q] = y_top + (q + 0.5) * dy;
			}
			this->M_y = static_cast<int>(y.size());

			if (write_to_console) {
				double r_max = 1.0;
				for (size_t q = 0; q + 1 < dy_cell.size(); ++q)
					r_max = std::max({r_max, dy_cell[q + 1] / dy_cell[q], dy_cell[q] / dy_cell[q + 1]});
				std::cout << "y mesh: " << M_y << " nodes, max neighbour ratio " << r_max << std::endl;
				if (r_max > 1.3) std::cerr << "Warning: y mesh grades quickly; increase taper_sigma.\n";
			}

			// ---------------------------------------------------------
			// Build epsilon_r(x,y)
			// ---------------------------------------------------------
			this->M_y = static_cast<int>(y.size());

			epsilon_r.assign(M_x, std::vector<double>(M_y, 0.0));          // <- make sure this exists
			std::vector<std::vector<int>> active_map(M_x, std::vector<int>(M_y, 0));

			for (int p = 0; p < M_x; ++p) {
				for (int q = 0; q < M_y; ++q) {
					const double n = interpolate(profile_n, y[q]);
					active_map[p][q] = interpolate(profile_is_active, y[q]);
		
					// Rib defintion
					if(std::abs(x[p]) <= wg_width/2.0) epsilon_r[p][q] = n * n;
					else epsilon_r[p][q] = n_air * n_air;
					if(std::abs(x[p]) < wg_width/2.0 + dielectric_thickness && std::abs(x[p]) > wg_width/2.0) epsilon_r[p][q] = n_SiO2 * n_SiO2;
					if(std::abs(x[p]) > wg_width/2.0 && std::abs(y[q]-y[0]) > air_thickness + etch_depth - dielectric_thickness) epsilon_r[p][q] = n_SiO2 * n_SiO2;
					if(std::abs(y[q]-y[0]) > etch_depth+air_thickness) epsilon_r[p][q] = n * n;
					if(std::abs(x[p]) < wg_width/2.0 + dielectric_thickness && std::abs(y[q]-y[0]) > air_thickness-dielectric_thickness && std::abs(y[q]-y[0]) < air_thickness) epsilon_r[p][q] = n_SiO2 * n_SiO2;
					if(std::abs(y[q]-y[0]) < air_thickness-dielectric_thickness) epsilon_r[p][q] = n_air * n_air;
				}
			}

			spatial_pos.resize(2);
			spatial_pos[0] = x;
			spatial_pos[1] = y;
			
			this->epsilon_r = epsilon_r;
			this->spatial_pos = spatial_pos;
			this->active_map = active_map;
			//~ this->profile_n = profile_n;
			//~ this->profile_y = profile_y;

			// ---------------------------------------------------------
			// Write mesh: x [um], y [um], relative permittivity, is_active
			// ---------------------------------------------------------
			if(this->write_files_out == true) {
				std::ofstream file("permittivity_mesh.dat");
				if (!file)
					throw std::runtime_error("Cannot write permittivity_mesh.dat");

				file << std::setprecision(10);
				file << "# x[um] y[um] eps_r active\n";

				for (int p = 0; p < M_x; ++p) {
					for (int q = 0; q < M_y; ++q) {
						file << x[p] * 1e6 << " "
							 << y[q] * 1e6 << " "
							 << epsilon_r[p][q] << " "
							 << active_map[p][q] << "\n";
					}
					file << "\n";
				}
			}
			
			// allow matrices to be defined..
			mesh_initialisation(true);
		}
		
		void E_TE() {
			solve_arbitrary_mode(0);
		}
		
		void E_TM() {
			solve_arbitrary_mode(1);
		}
		
		void H_TE() {
			solve_arbitrary_mode(2);
		}
		
		void H_TM() {
			solve_arbitrary_mode(3);
		}
		
		void solve_modes(){
			#pragma omp parallel num_threads(4)
			{
				#pragma omp single
				{
					#pragma omp task
					{ try { this->E_TE(); } catch (const std::exception& e) { std::cerr << "E_TE: " << e.what() << "\n"; } }

					#pragma omp task
					{ try { this->H_TE(); } catch (const std::exception& e) { std::cerr << "H_TE: " << e.what() << "\n"; } }

					#pragma omp task
					{ try { this->E_TM(); } catch (const std::exception& e) { std::cerr << "E_TM: " << e.what() << "\n"; } }

					#pragma omp task
					{ try { this->H_TM(); } catch (const std::exception& e) { std::cerr << "H_TM: " << e.what() << "\n"; } }
				}   // the implicit barrier at the end of the parallel region waits for all four tasks
			}
		}
		
		
		// Fraction of mode m's power (|E|^2) on nodes flagged active.
		// mode_type: 0 = E_TE, 1 = E_TM, 2 = H_TE, 3 = H_TM
		// m: index into the sorted mode list (0 = highest n_eff^2)
		// rib_only: also require |x| <= wg_width/2 (see notes)
		// Claude wrote this function.
		
		double active_confinement(int mode_type, size_t m, bool rib_only = false) const
		{
			if (!mesh_initilised)
				throw std::runtime_error("Simulation mesh not initialised.");
			if (mode_type < 0 || mode_type >= static_cast<int>(computed_modes.size()))
				throw std::out_of_range("Invalid mode_type.");

			const ModeResult& mr = computed_modes[mode_type];
			if (m >= mr.order.size())
				throw std::out_of_range("Mode not computed (did the solve converge?).");

			const int col = mr.order[m].second;
			const int Nq  = M_y - 2;

			double P_active = 0.0, P_total = 0.0;

			for (int p = 1; p <= M_x - 2; ++p) {
				for (int q = 1; q <= M_y - 2; ++q) {
					const int r = (p - 1) * Nq + (q - 1);          // same as index_of(p, q)
					const double I  = std::norm(mr.eigenvectors(r, col));
					const double dA = dx * dy_cell[q];            // dx is constant; dy_cell from the mesh builder

					P_total += I * dA;
					//~ if (in_active) P_active += I * dA;
					//~ P_total += I;

					bool in_active = (active_map[p][q] == 1);
					if (rib_only && std::abs(spatial_pos[0][p]) > wg_width / 2.0)
						in_active = false;

					if (in_active) P_active += I*dA;
				}
			}
			return (P_total > 0.0) ? P_active / P_total : 0.0;
		}
};

// EXAMPLE 1: READING FROM A FILE
void example_1(){	
	// Create simulation object.
	wg_simulation sim1;
		
	// Import refractive index profile
	sim1.set_file_name_refractive_index_profile("IQE_n_profile.dat");
	
	// Optional
	// sim1.set_dx(0.1e-6);
	// sim1.set_dy(1e-9);
	// sim.set_propagation_wavelength(1550e-9);
	
	// Always initialise rib WG geomtery lastlast.
	// input: etch depth, WG width, window width (simulation), dielectric thickness
	sim1.initialise_rib_WG(1.85e-6, 2e-6, 10e-6, 300e-9);
	
	// Threaded function sets up all mode type matrices in parallel and solves
	sim1.solve_modes();
	
	// .. Or 
	sim1.E_TE();
	
	return;
}

// EXAMPLE 2: USING EPITAXY BUILDER
void example_2(){
	
	// First Define an epi profile. This is done by specifiying nodes in growth plane.
	// profile_y[] is the spatial co-ordinate nodes for the growth.
	// profile_n[] is the spatial nodes for refracrtive index.
	// profile_is_active marks out which region of the epitaxy is optically active.
	//	The purpose of profile_is_active is to allow the user to arbitrarily define 
	//  a variable y-mesh about optically active regions.
	
	std::vector<double> profile_y, profile_n;
	std::vector<int> profile_is_active;
	
	// The wg_solver code will interpolate linearly between nodes. Therefore, if you
	// want to define an abrupt interface you must duplicate node entries as follows:
	
	profile_y = {
		0.0, // start
		1.85e-6, // end of layer1 at y=1um
		1.85e-6, // start of layer2 at y=1um
		2.0e-6, // end of layer2 at y=2um
		2.0e-6, // start of layer3 at y=2um
		3.0e-6 // end of layer3 at 3um. 
	};
	
	// This makes it really easy to define graded layers, since you just remove 
	//  a starting or ending spatial node pair (in all epitaxy profile structures).
	
	profile_n = {
		3.0, // start
		3.0, // end of layer1 at y=1um
		3.5, // start of layer2 at y=1um
		3.5, // end of layer2 at y=2um
		3.0, // start of layer3 at y=2um
		3.0 // end of layer3 at 3um. 
	};
	
	profile_is_active = {
		0, // start
		0, // end of layer1 at y=1um
		1, // start of layer2 at y=1um
		1, // end of layer2 at y=2um
		0, // start of layer3 at y=2um
		0 // end of layer3 at 3um. 
	};
	
	EpiProfile epi(profile_y, profile_n, profile_is_active);
	
	// Create simulation object.
	wg_simulation sim1;
	sim1.set_variable_y_mesh(1e-9, 50e-9, 1.0e-6);
	sim1.initialise_refractive_index_profile(epi);
	sim1.initialise_rib_WG(1.85e-6-0.2e-6, 2e-6, 10e-6, 300e-9);
	sim1.E_TE(); // Solve for E_TE modes
	
	// Solve for optical confinement factor.
	double gamma = sim1.active_confinement(0, 0, true);   // E_TE, first mode
	std::cout << "gamma_0_0 = " << gamma << std::endl;
	
	return;
}
	
int main(int argc, char* argv[])
{
	setvbuf(stdout, NULL, _IONBF, 0);
	
	example_2();

	return 0;
}
