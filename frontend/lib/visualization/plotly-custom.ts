
import Plotly from "plotly.js/lib/core";
import scatter from "plotly.js/lib/scatter";
import parcoords from "plotly.js/lib/parcoords";
import scatter3d from "plotly.js/lib/scatter3d";
import createPlotlyComponent, {
  type PlotParams
} from "react-plotly.js/factory";

/**
 * Registra exclusivamente os tipos de trace utilizados
 * pelo ML Visual Analytics.
 *
 * scatter: visualização complementar 2D.
 * scatter3d: exploração espacial tridimensional.
 * parcoords: coordenadas paralelas.
 */
Plotly.register([scatter, scatter3d, parcoords]);

/**
 * Exporta a instância central do Plotly.
 *
 * Permite executar operações imperativas, como restyle,
 * relayout e animações, sobre o mesmo runtime utilizado
 * pelo wrapper React.
 *
 * Não cria uma segunda instância do Plotly.
 */
export const PlotlyAPI = Plotly;

/**
 * Componente React utilizado nas visualizações.
 */
export const Plot = createPlotlyComponent(Plotly);

/**
 * Contrato das propriedades aceitas pelo componente Plot.
 *
 * Inclui suporte às propriedades de frames do react-plotly.js.
 */
export type PlotlyPlotProps = PlotParams;

/**
 * Tipos de trace registrados neste bundle.
 */
export const REGISTERED_TRACE_TYPES = [
  "scatter",
  "scatter3d",
  "parcoords"
] as const;
