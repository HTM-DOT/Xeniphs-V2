float4 VSMain(uint id : SV_VertexID) : SV_Position { return float4(0, 0, 0, 1); }
float4 PSMain() : SV_Target { return float4(0, 0, 0, 1); }
